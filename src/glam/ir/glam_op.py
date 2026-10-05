from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import finch
import numpy as np
from finch.algebra import AbstractFill, DynamicFill, StaticFill, ftype

from . import glam_nodes as glm


class EagerGlamOp(ABC):
    def __str__(self) -> str:
        return type(self).__name__.removesuffix("Op").lower()

    @abstractmethod
    def element_type(self, arg_types: tuple[Any, ...]):
        pass

    @abstractmethod
    def fill_value(self, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
        """Infer this operation's tensor fill from its operand fills."""
        pass

    @abstractmethod
    def evaluate(self, args: tuple[Any, ...]):
        pass


def infer_eager_fill(op: Any, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
    """Dispatch fill inference without exposing operation details to analyses."""
    if not isinstance(op, EagerGlamOp):
        raise TypeError(f"{op} is not an EagerGlamOp")
    return op.fill_value(arg_fills)


# Eager results are built with NumPy rather than Finch's eager interface, which
# computes through the Julia runtime. Plans are compiled for the fills their
# arguments are expected to have, and the interpreter can only give a tensor
# that fill if Python owns its storage.
class _ArangeOp(EagerGlamOp):
    def evaluate(self, args: tuple[Any, ...]):
        return finch.asarray(np.arange(*args, dtype=np.int64)).with_fill(
            self.fill_value(())
        )

    def element_type(self, arg_types: tuple[Any, ...]):
        return ftype(np.int64)

    def fill_value(self, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
        # arange is dense and therefore has no meaningful sparse background.
        # Use the max integer sentinel
        return StaticFill(np.iinfo(np.int64).max)


class _FullOp(EagerGlamOp):
    def evaluate(self, args: tuple[Any, ...]):
        shape, fill_value = args
        # Like finch.full, the fill is the dynamic fill value.
        result = finch.asarray(np.full(shape, fill_value))
        return result.with_fill(DynamicFill(fill_value, ftype(fill_value)))

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[1]

    def fill_value(self, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
        return arg_fills[1]


arange = _ArangeOp()
full = _FullOp()
