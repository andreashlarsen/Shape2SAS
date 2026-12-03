#!/usr/bin/python3
"""
Agreement tests between the optional AUSAXS backend (pyausaxs) and the default pair-distance calculation.
"""

import contextlib
import io

import numpy as np
import pytest

from shape2sas.particle import create_particle
from shape2sas.subunits import Sphere

Q = np.linspace(0.001, 0.5, 400)


def ausaxs_bin_width():
    """
    the backend's own bin width
    """
    import pyausaxs
    return float(pyausaxs.settings.get("bin_width"))


def quiet(func, *args, **kwargs):
    """run func without its progress chatter reaching the captured output"""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def sphere(Npoints=4000, radius=40., seed=0):
    """
    a reproducible sphere: returns a function giving its point distribution for the histogram settings passed to it, drawn from
    the same seed each time, so that both backends see the same points
    """
    particle = create_particle(Sphere(radius=radius))

    def points(**settings):
        return quiet(particle.generate_points, Npoints, rng=seed, **settings)
    return points


def pr(points, prpoints=100, polydispersity=0.0, use_ausaxs=False):
    distribution = points(prpoints=prpoints, polydispersity=polydispersity, use_ausaxs=use_ausaxs)
    return quiet(lambda: distribution.histogram)


def Pq(points, **kwargs):
    return pr(points, **kwargs).form_factor(Q)


def max_rel_deviation(a, b):
    """
    largest relative deviation between two form factors
    """
    significant = np.abs(b) > 1e-3
    return np.max(np.abs(a[significant] - b[significant]) / np.abs(b[significant]))


# ---------------------------------------------------------------------------
# the distance histogram itself
# ---------------------------------------------------------------------------

def test_histogram_is_the_unordered_pair_sum():
    """
    AUSAXS sums the contrast product over every ordered pair including the
    self-terms; shape2sas wants the sum over unordered pairs i < j only.
    distance_histogram() applies that correction, so its counts must add up
    to (sum(w)^2 - sum(w^2)) / 2 exactly.
    """
    pytest.importorskip("pyausaxs")
    from shape2sas.ausaxs_debye import distance_histogram

    for N in (50, 200, 1000):
        for seed in (0, 1):
            rng = np.random.default_rng(seed)
            x, y, z = (rng.uniform(-30, 30, N) for _ in range(3))
            # mixed signs: a core-shell model has negative contrast points
            w = rng.uniform(-1, 2, N)

            _, h = distance_histogram(x, y, z, w)
            expected = (w.sum()**2 - np.sum(w**2)) / 2
            assert abs(h.sum() - expected) <= 1e-6 * abs(expected), (
                "N=%d seed=%d: histogram sums to %.6f, expected %.6f - the "
                "self-term subtraction or the factor of two is wrong"
                % (N, seed, h.sum(), expected))


def test_histogram_grid_is_uniform_from_zero():
    """
    the returned r values must be a regular grid starting at 0, since
    PairDistanceDistribution keeps them as the full-resolution h(r) and merges neighbouring bins for p(r)
    """
    pytest.importorskip("pyausaxs")
    from shape2sas.ausaxs_debye import distance_histogram

    bin_width = ausaxs_bin_width()
    rng = np.random.default_rng(0)
    x, y, z = (rng.uniform(-30, 30, 500) for _ in range(3))
    r, h = distance_histogram(x, y, z, np.ones(500))

    assert r[0] == 0.0, "first bin is not at r = 0"
    spacing = np.diff(r)
    assert np.allclose(spacing, bin_width), (
        "bin spacing is not uniform at %g A (got %g..%g) - if AUSAXS changed "
        "its default bin width or switched to weighted bins, the p(r) grid "
        "changes with it" % (bin_width, spacing.min(), spacing.max()))
    assert h[-1] != 0, "trailing empty bins were not trimmed"


# ---------------------------------------------------------------------------
# agreement with the default path
# ---------------------------------------------------------------------------

def test_dmax_rg_and_i0_match_default():
    """the moments of p(r) must not depend on which backend produced it"""
    pytest.importorskip("pyausaxs")
    bin_width = ausaxs_bin_width()
    p = sphere()

    default = pr(p, use_ausaxs=False)
    ausaxs = pr(p, use_ausaxs=True)

    assert abs(ausaxs.dmax - default.dmax) <= 2 * bin_width, (
        "dmax differs by more than a bin: %.4f vs %.4f" % (ausaxs.dmax, default.dmax))

    rg_d, rg_a = default.Rg, ausaxs.Rg
    assert abs(rg_a - rg_d) <= 0.005 * rg_d, (
        "Rg differs by %.3f%%: %.4f vs %.4f"
        % (100 * abs(rg_a - rg_d) / rg_d, rg_a, rg_d))

    pf_d, pf_a = default.prefactor(), ausaxs.prefactor()
    assert abs(pf_a - pf_d) <= 0.005 * abs(pf_d), (
        "prefactor differs by %.3f%%: %.6e vs %.6e"
        % (100 * abs(pf_a - pf_d) / abs(pf_d), pf_a, pf_d))


def test_form_factor_matches_default():
    """
    P(q) from the two backends must agree with a converged reference.
    """
    pytest.importorskip("pyausaxs")
    p = sphere()

    reference = Pq(p, prpoints=2000, use_ausaxs=False)
    ausaxs = Pq(p, prpoints=100, use_ausaxs=True)
    default = Pq(p, prpoints=100, use_ausaxs=False)

    err_a = max_rel_deviation(ausaxs, reference)
    err_d = max_rel_deviation(default, reference)

    assert err_a <= 0.02, (
        "AUSAXS P(q) deviates from the converged reference by %.2f%%" % (100 * err_a))
    assert err_a <= err_d, (
        "AUSAXS P(q) (%.2f%%) deviates from the converged reference by %.2f%%" % (100 * err_d))


def test_polydisperse_moments_match_default():
    """polydispersity averaging must give the same moments on either backend"""
    pytest.importorskip("pyausaxs")
    bin_width = ausaxs_bin_width()
    p = sphere()

    default = pr(p, polydispersity=0.1, use_ausaxs=False)
    ausaxs = pr(p, polydispersity=0.1, use_ausaxs=True)

    assert np.allclose(np.diff(ausaxs.r_hist), bin_width), (
        "the polydisperse AUSAXS path must smear on the native grid")
    assert abs(ausaxs.dmax - default.dmax) <= 4 * bin_width, (
        "dmax differs: %.4f vs %.4f" % (ausaxs.dmax, default.dmax))

    rg_d, rg_a = default.Rg, ausaxs.Rg
    assert abs(rg_a - rg_d) <= 0.005 * rg_d, (
        "Rg differs by %.3f%%" % (100 * abs(rg_a - rg_d) / rg_d))


def test_polydisperse_form_factor_matches_default():
    """
    P(q) under polydispersity must be no worse than the default path.
    """
    pytest.importorskip("pyausaxs")
    p = sphere()

    reference = Pq(p, prpoints=2000, polydispersity=0.05, use_ausaxs=False)
    err_a = max_rel_deviation(Pq(p, prpoints=100, polydispersity=0.05, use_ausaxs=True), reference)
    err_d = max_rel_deviation(Pq(p, prpoints=100, polydispersity=0.05, use_ausaxs=False), reference)

    assert err_a <= 0.03, (
        "AUSAXS P(q) deviates from the converged reference by %.2f%%" % (100 * err_a))
    assert err_a <= err_d, (
        "AUSAXS P(q) (%.2f%%) is worse than the default path (%.2f%%)"
        % (100 * err_a, 100 * err_d))


# ---------------------------------------------------------------------------
# p(r) presentation and scattering prefactor
# ---------------------------------------------------------------------------

def test_pr_has_roughly_prpoints_bins():
    """the fine AUSAXS histogram is merged for presentation, so -Np is respected on either backend"""
    pytest.importorskip("pyausaxs")
    p = sphere()

    for prpoints in (50, 100):
        default = pr(p, prpoints=prpoints, use_ausaxs=False)
        ausaxs = pr(p, prpoints=prpoints, use_ausaxs=True)
        assert len(default.r) == prpoints
        assert abs(len(ausaxs.r) - prpoints) <= 0.25 * prpoints, (
            "AUSAXS p(r) has %d bins, requested %d" % (len(ausaxs.r), prpoints))
        assert np.amax(ausaxs.pr) == 1.0
        assert len(ausaxs.r_hist) > len(ausaxs.r), "P(q) must be calculated from the full-resolution histogram"


def test_prefactor_is_independent_of_binning():
    """the prefactor is a property of the particle, so it must not change with prpoints"""
    p = sphere()
    prefactors = [pr(p, prpoints=prpoints).prefactor() for prpoints in (50, 100, 400)]
    assert np.allclose(prefactors, prefactors[0], rtol=1e-5), "the prefactor depends on prpoints: %s" % prefactors


def test_i0_of_homogeneous_particle():
    """
    for a homogeneous particle every pair has contrast product sld^2, so the Monte Carlo
    estimate of the mean squared contrast is exact and I(0) = conc * V * sld^2 * 1E-4
    """
    sld, conc = 2.0, 0.02
    particle = create_particle(Sphere(radius=40.).at(sld=sld))
    p = quiet(particle.generate_points, 2000, rng=0, use_ausaxs=False)

    pdd = quiet(lambda: p.histogram)
    I0, Pq0 = conc * pdd.prefactor(), pdd.form_factor(np.array([0.0]))
    expected = conc * p.volume * sld**2 * 1E-4
    assert abs(I0 - expected) <= 1e-5 * expected, "I(0) = %.6e, expected %.6e" % (I0, expected)
    assert abs(Pq0[0] - 1.0) <= 1e-6, "P(0) = %.6f, expected 1" % Pq0[0]
