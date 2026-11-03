"""Run Glam Assembly as a Julia module."""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping
from typing import Any

from finch.algebra import TensorFType
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import JuliaOwnedTensor

from ..compile.julia_lowerer import JuliaLowerer
from ..ir.assembly_nodes import AssemblyNode, Function, IfElse, Return, While
from ..ir.core_nodes import Alias
from ..passes.assembly_optimize.insert_releases import InsertReleases
from ..passes.passes import PassContext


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
    returning to Python until the function returns.

    The module reuses the storage of the tensors it allocates, between and
    across calls, through free pools. The tensors it returns are left to the
    Julia GC.
    """

    def __init__(self, function: Function, ftypes: dict[Alias, TensorFType]):
        self.module_name = f"GlamModule_{uuid.uuid4().hex}"
        released = InsertReleases().run(function, PassContext())
        self.source = JuliaLowerer()(released, self.module_name)
        jl.seval(self.source)
        self.module = jl.seval(self.module_name)
        self.args = function.args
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

    @staticmethod
    def keep(tensor: JuliaOwnedTensor) -> None:
        """Leave the storage of a returned tensor to the Julia GC."""

    def _wrap_result(self, ftype: TensorFType, raw: Any) -> JuliaOwnedTensor:
        shape = tuple(int(dim) for dim in reversed(jl.size(raw)))
        return JuliaOwnedTensor(ftype, shape, self.keep, raw, False)

    def __call__(self, *args, transposes: Mapping[Alias, Any] | None = None):
        """Run the driver on args. transposes holds the transposes provided
        for the matrix arguments, which a transpose of them returns."""
        jl_args = [tensor_to_jl(arg) for arg in args]
        # The matrices are passed as the very Julia objects the driver gets,
        # since the transposes are looked up by identity.
        bound = dict(zip(self.args, jl_args, strict=True))
        provided = (transposes or {}).items()
        jl_matrices = jl.Vector[jl.Any]([bound[alias] for alias, _ in provided])
        jl_transposes = jl.Vector[jl.Any]([tensor_to_jl(tns) for _, tns in provided])
        raws = self.module.glam_call(jl_matrices, jl_transposes, *jl_args)
        values = tuple(
            self._wrap_result(ftype, raw)
            for ftype, raw in zip(self.return_ftypes, raws, strict=True)
        )
        return values[0] if len(values) == 1 else values
