"""Program-normalization passes for GLAM."""

from .core import EagerArgHoisting, EagerOpHoisting

__all__ = ("EagerArgHoisting", "EagerOpHoisting")
