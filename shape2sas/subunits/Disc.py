from .EllipticalCylinder import EllipticalCylinder

class Disc(EllipticalCylinder):
    """
    An elliptical disc, i.e. an elliptical cylinder.
    a, b   : semi-axes of the cross section, along x and y
    length : length along z
    """
    aliases = ["disc","disk","ellipticaldisc"]
