"""Run Glam Assembly as a Julia module."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from finch.algebra import TensorFType
from finch.compile_jl.interop import jl_tensor_to_python, tensor_to_jl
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


def julia_source(function: Function, module_name: str) -> str:
    """The Julia module module_name of the Glam Assembly function, with its
    releases inserted."""
    released = InsertReleases().run(function, PassContext())
    return JuliaLowerer()(released, module_name)


class GlamJuliaModule:
    """A Glam Assembly function compiled to a Julia module, called without
    returning to Python until the function returns.

    The module reuses the storage of the tensors it allocates, between and
    across calls, through free pools. The tensors it returns are left to the
    Julia GC.
    """

    def __init__(
        self, source: str, return_ftypes: tuple[TensorFType, ...] | None
    ):
        """source is the text of a Julia module from JuliaLowerer, loaded
        under a fresh name so each load has its own pools. Without
        return_ftypes, the formats of the results are read off the Julia
        tensors returned."""
        self.module_name = f"GlamModule_{uuid.uuid4().hex}"
        self.source, renamed = re.subn(
            r"^module \w+", f"module {self.module_name}", source, count=1,
            flags=re.MULTILINE,
        )
        if not renamed:
            raise ValueError("The Julia source does not define a module")
        jl.seval(self.source)
        self.module = jl.seval(self.module_name)
        if not jl.isdefined(self.module, jl.Symbol("GLAM_ARG_NAMES")):
            raise ValueError(
                "The Julia module does not define GLAM_ARG_NAMES, regenerate it"
                " with GlamExecutor.dump_kernels"
            )
        self.arg_names = tuple(str(name) for name in self.module.GLAM_ARG_NAMES)
        self.return_ftypes = return_ftypes
        self.inferred_ftypes: dict[Any, TensorFType] = {}

    @classmethod
    def from_function(
        cls, function: Function, ftypes: dict[Alias, TensorFType]
    ) -> GlamJuliaModule:
        """The module of the Glam Assembly function, whose aliases have the
        formats ftypes."""
        source = julia_source(function, "GlamModule")
        return cls(source, cls._return_ftypes(function, ftypes))

    @classmethod
    def from_file(cls, path: str | Path) -> GlamJuliaModule:
        """The module in the Julia file path, as GlamExecutor.dump_kernels
        writes it."""
        return cls(Path(path).read_text(), None)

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

    def _infer_ftype(self, raw: Any) -> TensorFType:
        """The format of the Julia tensor raw, cached by its Julia type."""
        key = jl.typeof(raw)
        ftype = self.inferred_ftypes.get(key)
        if ftype is None:
            ftype = jl_tensor_to_python(raw).ftype
            self.inferred_ftypes[key] = ftype
        return ftype

    def _wrap_result(self, ftype: TensorFType, raw: Any) -> JuliaOwnedTensor:
        shape = tuple(int(dim) for dim in reversed(jl.size(raw)))
        return JuliaOwnedTensor(ftype, shape, self.keep, raw, False)

    def __call__(
        self,
        *args,
        transposes: Sequence[tuple[Any, tuple[int, ...], Any]] = (),
    ):
        """Run the driver on args. transposes holds the (source, perm, target)
        triples of the transposes provided, which a transpose of source by
        perm returns."""
        jl_args = [tensor_to_jl(arg) for arg in args]
        # Each tensor is passed as one Julia object, the one the driver gets
        # for an argument, since the transposes are looked up by identity.
        jl_tensors = {id(arg): jl_arg for arg, jl_arg in zip(args, jl_args)}
        for _, _, target in transposes:
            if id(target) not in jl_tensors:
                jl_tensors[id(target)] = tensor_to_jl(target)
        sources = [jl_tensors[id(source)] for source, _, _ in transposes]
        targets = [jl_tensors[id(target)] for _, _, target in transposes]
        perms = [jl.Vector[jl.Int]([*perm]) for _, perm, _ in transposes]
        raws = self.module.glam_call(
            jl.Vector[jl.Any](sources),
            jl.Vector[jl.Any](perms),
            jl.Vector[jl.Any](targets),
            *jl_args,
        )
        ftypes = self.return_ftypes
        if ftypes is None:
            ftypes = tuple(self._infer_ftype(raw) for raw in raws)
        values = tuple(
            self._wrap_result(ftype, raw)
            for ftype, raw in zip(ftypes, raws, strict=True)
        )
        return values[0] if len(values) == 1 else values
