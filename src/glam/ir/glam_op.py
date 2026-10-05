from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import finch
import numpy as np
from finch.algebra import AbstractFill, DynamicFill, StaticFill, apply_fill, ftype

from . import glam_nodes as glm


class GlamOp(ABC):
    def __str__(self) -> str:
        return type(self).__name__.removesuffix("Op").lower()

    @abstractmethod
    def element_type(self, arg_types: tuple[Any, ...]):
        pass

    @abstractmethod
    def fill_value(self, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
        """Infer this operation's tensor fill from its operand fills."""
        pass


def infer_fill(op: Any, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
    """Dispatch fill inference without exposing operation details to analyses."""
    if isinstance(op, GlamOp):
        return op.fill_value(arg_fills)
    if all(isinstance(fill, StaticFill) for fill in arg_fills):
        return StaticFill(op(*tuple(fill.value for fill in arg_fills)))
    return apply_fill(op, *arg_fills)


class _ResolvableOp(GlamOp):
    @abstractmethod
    def resolve(
        self,
        args: tuple[glm.Expression, ...],
        materialize_scalar: Callable[[glm.Expression], glm.Access],
    ) -> tuple[glm.Expression, tuple[glm.Einsum, ...]]:
        pass


class EagerOnlyOp(GlamOp):
    @abstractmethod
    def evaluate(self, args: tuple[Any, ...]):
        pass


class _ArangeOp(EagerOnlyOp):
    def evaluate(self, args: tuple[Any, ...]):
        return finch.arange(*args)

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[0]

    def fill_value(self, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
        # arange is dense and therefore has no meaningful sparse background.
        # Use the max integer sentinel
        return StaticFill(np.iinfo(np.int64).max)

# TODO: deprecated remove
class _FillTensorOp(EagerOnlyOp):
    def evaluate(self, args: tuple[Any, ...]):
        if len(args) != 2:
            raise TypeError("fill tensor expects shape and fill value")
        shape, fill_value = args
        return finch.FillTensor((int(shape),), fill_value)

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[1]

    def fill_value(self, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
        return arg_fills[1]


class _FullOp(EagerOnlyOp):
    def evaluate(self, args: tuple[Any, ...]):
        return finch.full(*args)

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[1]

    def fill_value(self, arg_fills: tuple[AbstractFill, ...]) -> AbstractFill:
        return arg_fills[1]


arange = _ArangeOp()
# TODO: deprecated remove
fill_tensor = _FillTensorOp()
full = _FullOp()
