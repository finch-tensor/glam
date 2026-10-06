from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import finch
import numpy as np
from finch.algebra import AbstractFill, StaticFill, ftype

from . import glam_nodes as glm


class EagerGlamOp(ABC):
    def __str__(self) -> str:
        return type(self).__name__.removesuffix("Op").lower()

    @abstractmethod
    def element_type(self, arg_types: tuple[Any, ...]):
        pass

    @abstractmethod
    def infer_fill_value_from_args(
        self, arg_fills: tuple[AbstractFill, ...]
    ) -> AbstractFill:
        """Infer this operation's tensor fill from its operand fills."""
        pass

    def evaluate(self, args: tuple[Any, ...], expected_fill: AbstractFill):
        """Compute this operation's result, giving it the fill that fill
        analysis expects the result to have."""
        return self._evaluate(args).with_fill(expected_fill)

    @abstractmethod
    def _evaluate(self, args: tuple[Any, ...]):
        """Compute this operation's result."""
        pass


# Eager results are built with NumPy rather than Finch's eager interface, which
# computes through the Julia runtime. Plans are compiled for the fills their
# arguments are expected to have, and the interpreter can only give a tensor
# that fill if Python owns its storage.
class _ArangeOp(EagerGlamOp):
    def _evaluate(self, args: tuple[Any, ...]):
        return finch.asarray(np.arange(*args, dtype=np.int64))

    def element_type(self, arg_types: tuple[Any, ...]):
        return ftype(np.int64)

    def infer_fill_value_from_args(
        self, arg_fills: tuple[AbstractFill, ...]
    ) -> AbstractFill:
        # arange is dense and therefore has no meaningful sparse background.
        # Use the max integer sentinel
        return StaticFill(np.iinfo(np.int64).max)


class _FullOp(EagerGlamOp):
    def _evaluate(self, args: tuple[Any, ...]):
        shape, fill_value = args
        return finch.asarray(np.full(shape, fill_value))

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[1]

    def infer_fill_value_from_args(
        self, arg_fills: tuple[AbstractFill, ...]
    ) -> AbstractFill:
        return arg_fills[1]


arange = _ArangeOp()
full = _FullOp()
