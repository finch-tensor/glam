"""Run Glam Assembly as a Julia module."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

from finch.algebra import TensorFType
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import DefaultFinchJLRuntime, JuliaOwnedTensor

from ..compile.julia_lowerer import JuliaLowerer
from ..ir.assembly_nodes import AssemblyNode, Function, IfElse, Return, While
from ..ir.core_nodes import Alias
from .runtime import JL_RUNTIME


def returns(node: AssemblyNode) -> Iterator[Return]:
    """The returns of node, in program order."""
    match node:
        case Return():
            yield node
        case Function(_, _, bodies) | While(_, bodies):
            for body in bodies:
                yield from returns(body)
        case IfElse(_, if_bodies, else_bodies):
            for body in (*if_bodies, *else_bodies):
                yield from returns(body)


class GlamJuliaModule:
    """A Glam Assembly function compiled to a Julia module, called without
    returning to Python until the function returns."""

    def __init__(
        self,
        function: Function,
        ftypes: dict[Alias, TensorFType],
        runtime: DefaultFinchJLRuntime = JL_RUNTIME,
    ):
        # The runtime the returned tensors are released to.
        self.runtime = runtime
        self.module_name = f"GlamModule_{uuid.uuid4().hex}"
        self.source = JuliaLowerer()(function, self.module_name)
        jl.seval(self.source)
        self.driver = getattr(
            jl.seval(self.module_name), function.name.val
        )
        self.return_ftypes = self._return_ftypes(function, ftypes)

    @staticmethod
    def _return_ftypes(
        function: Function, ftypes: dict[Alias, TensorFType]
    ) -> tuple[TensorFType, ...]:
        signatures = {
            tuple(ftypes[alias] for alias in ret.args) for ret in returns(function)
        }
        if len(signatures) != 1:
            raise ValueError(
                f"{function.name.val} must return values of one set of formats"
            )
        return signatures.pop()

    def _wrap_result(self, ftype: TensorFType, raw: Any) -> JuliaOwnedTensor:
        shape = tuple(int(dim) for dim in reversed(jl.size(raw)))
        return JuliaOwnedTensor(ftype, shape, self.runtime.release, raw, False)

    def __call__(self, *args):
        raws = self.driver(*(tensor_to_jl(arg) for arg in args))
        values = tuple(
            self._wrap_result(ftype, raw)
            for ftype, raw in zip(self.return_ftypes, raws, strict=True)
        )
        return values[0] if len(values) == 1 else values
