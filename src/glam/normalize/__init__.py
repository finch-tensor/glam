"""Program-normalization passes for GLAM."""

from .eager_arg_hoisting import EagerArgHoisting
from .eager_op_hoisting import EagerOpHoisting

__all__ = ("EagerArgHoisting", "EagerOpHoisting")
