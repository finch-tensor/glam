"""Normalization passes over the Glam IR."""

from .eager_arg_hoisting import EagerArgHoisting
from .eager_op_hoisting import EagerOpHoisting

__all__ = ("EagerArgHoisting", "EagerOpHoisting")
