from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import finch

from . import nodes as glm


class _GlamOp(ABC):
    def __str__(self) -> str:
        return type(self).__name__.removesuffix("Op").lower()

    @abstractmethod
    def element_type(self, arg_types: tuple[Any, ...]):
        pass


class _ResolvableOp(_GlamOp):
    @abstractmethod
    def resolve(
        self,
        args: tuple[glm.Expression, ...],
        materialize_scalar: Callable[[glm.Expression], glm.Access],
    ) -> tuple[glm.Expression, tuple[glm.Einsum, ...]]:
        pass


class _EagerOnlyOp(_GlamOp):
    @abstractmethod
    def evaluate(self, args: tuple[Any, ...]):
        pass


class _ArangeOp(_EagerOnlyOp):
    def evaluate(self, args: tuple[Any, ...]):
        return finch.arange(*args)

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[0]


class _FillTensorOp(_EagerOnlyOp):
    def evaluate(self, args: tuple[Any, ...]):
        if len(args) != 2:
            raise TypeError("fill tensor expects shape and fill value")
        shape, fill_value = args
        return finch.FillTensor((int(shape),), fill_value)

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[1]


class _FullOp(_EagerOnlyOp):
    def evaluate(self, args: tuple[Any, ...]):
        return finch.full(*args)

    def element_type(self, arg_types: tuple[Any, ...]):
        return arg_types[1]


arange = _ArangeOp()
fill_tensor = _FillTensorOp()
full = _FullOp()
