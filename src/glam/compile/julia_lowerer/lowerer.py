"""Lower Glam Assembly to the source of a Julia module.

The module holds the Finch kernels of the program as they were compiled, and a
driver function which runs the control flow of the program around them, so a
call never returns to Python until the program does.
"""

from __future__ import annotations

import re
from typing import Any

from finch.algebra import TensorFType
from finch.compile_jl.types import (
    _julia_literal,
    _leaf_type_str,
    ftype_to_jl_constructor_str,
)
from finch.tensor import ScalarFType, ShortCircuitScalarFType
from finch.tensor.fiber_tensor import FiberTensorFType
from finch.tensor.level.dense_level import DenseLevelFType
from finch.tensor.level.element_level import ElementLevelFType
from finch.tensor.level.sparse_bytemap_level import SparseByteMapLevelFType
from finch.tensor.level.sparse_hash_level import SparseHashLevelFType
from finch.tensor.level.sparse_list_level import SparseListLevelFType

from ...ir.assembly_nodes import (
    AssemblyNode,
    Break,
    Continue,
    Function,
    IfElse,
    Initialize,
    OpaqueFinchKernel,
    Return,
    Scalar,
    Transpose,
    While,
    kernels,
)
from ...ir.core_nodes import Alias, Literal
from ...backend.runtime import JULIA_KERNELS

TAB = "    "

# Helpers finch-tensor defines in Main at startup, which the kernels call.
JULIA_HELPERS = """\
first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]
"""

# Names an alias must not shadow in the driver function.
RESERVED_NAMES = frozenset(
    {
        "baremodule", "begin", "break", "catch", "const", "continue", "do",
        "else", "elseif", "end", "export", "false", "finally", "for",
        "function", "global", "if", "import", "let", "local", "macro",
        "module", "quote", "return", "struct", "true", "try", "using",
        "while", "Finch", "Int", "error", "fill", "zeros", "first_arg",
        "finch_size", "glam_transpose",
    }
)  # fmt: skip


def _mul(a: str, b: str) -> str:
    """Julia source for a * b, folding a factor of 1."""
    if a == "1":
        return b
    if b == "1":
        return a
    return f"{a} * {b}"


def _succ(pos: str) -> str:
    """Julia source for pos + 1, folding a literal pos."""
    return str(int(pos) + 1) if pos.isdigit() else f"{pos} + 1"


def _plus_one(elem_t: str, length: str) -> str:
    """A 0-based index buffer of zeros, as interop passes index buffers."""
    if length == "0":
        return f"Finch.PlusOneVector({elem_t}[])"
    return f"Finch.PlusOneVector(zeros({elem_t}, {length}))"


def _level_alloc_str(level_ftype: Any, dims: tuple[str, ...], pos: str) -> str:
    """Julia source for the level level_ftype.construct(dims, pos=pos) after
    conversion to Julia."""
    match level_ftype:
        case ElementLevelFType():
            elem_t = _leaf_type_str(level_ftype.element_type)
            fill = _julia_literal(level_ftype.fill_value)
            return f"Finch.ElementLevel({fill}, fill({elem_t}({fill}), {pos}))"
        case DenseLevelFType():
            child = _level_alloc_str(level_ftype.lvl_t, dims[1:], _mul(pos, dims[0]))
            return f"Finch.DenseLevel({child}, {dims[0]})"
        case SparseListLevelFType():
            pos_t = _leaf_type_str(level_ftype.position_type)
            dim_t = _leaf_type_str(level_ftype.dimension_type)
            child = _level_alloc_str(level_ftype.lvl_t, dims[1:], "0")
            return (
                f"Finch.SparseListLevel({child}, {dims[0]}, "
                f"{_plus_one(pos_t, _succ(pos))}, {_plus_one(dim_t, '0')})"
            )
        case SparseByteMapLevelFType():
            pos_t = _leaf_type_str(level_ftype.position_type)
            child_pos = _mul(pos, dims[0])
            child = _level_alloc_str(level_ftype.lvl_t, dims[1:], child_pos)
            return (
                f"Finch.SparseByteMapLevel({child}, {dims[0]}, "
                f"{_plus_one(pos_t, _succ(pos))}, zeros(Bool, {child_pos}), "
                f"{_plus_one(pos_t, '0')})"
            )
        case SparseHashLevelFType():
            pos_t = _leaf_type_str(level_ftype.position_type)
            dim_t = _leaf_type_str(level_ftype.dimension_type)
            single_writer = "true" if level_ftype.single_writer else "false"
            child = _level_alloc_str(level_ftype.lvl_t, dims[1:], "0")
            return (
                f"Finch.SparseHashLevel{{Int,{single_writer}}}({child}, {dims[0]}, "
                f"1, {_plus_one(pos_t, _succ(pos))}, UInt8[], "
                f"Tuple{{{pos_t},{dim_t},{pos_t}}}[], {pos_t}[], "
                f"{_plus_one(pos_t, '0')})"
            )
    raise NotImplementedError(
        f"Cannot allocate a {type(level_ftype).__name__} in a Julia module"
    )


def jl_alloc_str(ftype: TensorFType, dims: tuple[str, ...]) -> str:
    """Julia source for ftype.construct(dims) after conversion to Julia, where
    dims are Julia expressions for the extents."""
    match ftype:
        case FiberTensorFType():
            return f"Finch.Tensor({_level_alloc_str(ftype.lvl_t, dims, '1')})"
        case ScalarFType():
            elem_t = _leaf_type_str(ftype.element_type)
            fill = _julia_literal(ftype.fill_value)
            return f"Finch.Tensor(Finch.ElementLevel({fill}, [{elem_t}({fill})]))"
        case ShortCircuitScalarFType():
            return ftype_to_jl_constructor_str(ftype)
    raise NotImplementedError(
        f"Cannot allocate a {type(ftype).__name__} in a Julia module"
    )


class JuliaLowerer:
    """Generate the source of a Julia module which runs a Glam Assembly
    function as its driver function."""

    def __init__(self):
        self.names: dict[Alias, str] = {}
        # Identifiers in use, which a new alias name must avoid.
        self.taken: set[str] = set()
        self.assigned: dict[str, None] = {}

    def get_or_create_julia_name(self, alias: Alias) -> str:
        """The Julia identifier of alias, unique among the aliases."""
        if alias in self.names:
            return self.names[alias]
        base = re.sub(r"\W", "_", alias.name)
        if base[0].isdigit() or base in RESERVED_NAMES:
            base = f"_{base}"
        name = base
        suffix = 1
        while name in self.taken:
            name = f"{base}_{suffix}"
            suffix += 1
        self.names[alias] = name
        self.taken.add(name)
        return name

    def assign(self, alias: Alias) -> str:
        """The Julia identifier of alias, which the driver assigns."""
        name = self.get_or_create_julia_name(alias)
        self.assigned[name] = None
        return name

    def scalar(self, scalar: Scalar) -> str:
        match scalar:
            case Literal(value):
                return _julia_literal(value)
            case Alias():
                return f"{self.get_or_create_julia_name(scalar)}[]"

    def extent(self, scalar: Scalar) -> str:
        match scalar:
            case Literal(value):
                return str(int(value))
            case Alias():
                return f"Int({self.get_or_create_julia_name(scalar)}[])"

    @staticmethod
    def kernel_header_comment(k: int, block: OpaqueFinchKernel) -> str:
        arguments = ", ".join(
            f"{alias} :: {ftype}" for alias, ftype in block.arguments.items()
        )
        produced = ", ".join(str(alias) for alias in block.produced)
        return f"# block kernel {k}\n# arguments: {arguments}\n# produces: {produced}"

    def kernel_section(self, function: Function) -> str:
        """The source of each distinct kernel of function."""
        sections = []
        emitted = set()
        for k, block in enumerate(kernels(function)):
            if block.kernel.dynamic_args:
                raise NotImplementedError(
                    "Julia modules cannot run kernels with dynamic fills"
                )
            if block.kernel.func_name in emitted:
                sections.append(
                    f"{self.kernel_header_comment(k, block)}\n"
                    f"# reuses {block.kernel.func_name}"
                )
                continue
            emitted.add(block.kernel.func_name)
            sections.append(
                f"{self.kernel_header_comment(k, block)}\n{block.kernel.jl_code}"
            )
        return "\n\n".join(sections)

    def kernel_call(self, block: OpaqueFinchKernel, feed: str) -> list[str]:
        """Allocate the arguments block overwrites, then call its kernel."""
        lines = []
        args = tuple(block.arguments)
        live = [alias for alias in args if alias in block.live_args]
        for alias, ftype in block.arguments.items():
            if alias in block.live_args:
                continue
            dims = tuple(
                self.live_extent(block, live, idx) for idx in block.shape_vars[alias]
            )
            lines.append(f"{feed}{self.assign(alias)} = {jl_alloc_str(ftype, dims)}")
        call_args = [self.get_or_create_julia_name(alias) for alias in args]
        call_args += [
            f"finch_size({self.get_or_create_julia_name(args[pos])}, {axis})"
            for pos, axis in block.kernel.extents
        ]
        produced = "".join(f"{self.assign(alias)}, " for alias in block.produced)
        lines.append(
            f"{feed}({produced}) = {block.kernel.func_name}({', '.join(call_args)})"
        )
        return lines

    def live_extent(self, block: OpaqueFinchKernel, live: list[Alias], idx) -> str:
        """The extent idx names, measured on a live argument of block, or 1."""
        if idx is None:
            return "1"
        for alias in live:
            axes = block.shape_vars[alias]
            if idx in axes:
                name = self.get_or_create_julia_name(alias)
                return f"finch_size({name}, {axes.index(idx)})"
        return "1"

    def bodies(self, bodies: tuple[AssemblyNode, ...], indent: int) -> list[str]:
        return [line for body in bodies for line in self.statement(body, indent)]

    def statement(self, node: AssemblyNode, indent: int) -> list[str]:
        feed = TAB * indent
        match node:
            case OpaqueFinchKernel():
                return self.kernel_call(node, feed)
            case Initialize(tns, ftype, args):
                dims = tuple(self.extent(arg) for arg in args)
                return [f"{feed}{self.assign(tns)} = {jl_alloc_str(ftype, dims)}"]
            case Transpose(tns, src, _):
                src_name = self.get_or_create_julia_name(src)
                return [f"{feed}{self.assign(tns)} = glam_transpose({src_name})"]
            case While(cond, bodies):
                return [
                    f"{feed}while {self.scalar(cond)}",
                    *self.bodies(bodies, indent + 1),
                    f"{feed}end",
                ]
            case IfElse(cond, if_bodies, else_bodies):
                lines = [f"{feed}if {self.scalar(cond)}"]
                lines += self.bodies(if_bodies, indent + 1)
                if else_bodies:
                    lines.append(f"{feed}else")
                    lines += self.bodies(else_bodies, indent + 1)
                lines.append(f"{feed}end")
                return lines
            case Break():
                return [f"{feed}break"]
            case Continue():
                return [f"{feed}continue"]
            case Return(args):
                values = "".join(
                    f"{self.get_or_create_julia_name(alias)}, " for alias in args
                )
                return [f"{feed}return ({values})"]
        raise NotImplementedError(
            f"Cannot generate Julia for {type(node).__name__}"
        )

    def driver(self, function: Function, name: str) -> str:
        """The driver function, which runs the control flow of function."""
        args = [self.get_or_create_julia_name(alias) for alias in function.args]
        body = self.bodies(function.bodies, 1)
        assigned = [var for var in self.assigned if var not in args]
        local = [f"{TAB}local {', '.join(assigned)}"] if assigned else []
        return "\n".join(
            [
                f"function {name}({', '.join(args)})",
                *local,
                *body,
                "end",
            ]
        )

    def __call__(self, function: Function, module_name: str) -> str:
        self.names.clear()
        self.assigned.clear()
        name = re.sub(r"\W", "_", str(function.name.val))
        # No alias may shadow the driver function.
        self.taken = {name}
        sections = [
            f"module {module_name}",
            "using Finch",
            JULIA_HELPERS,
            JULIA_KERNELS.read_text(),
            self.kernel_section(function),
            self.driver(function, name),
            "end",
        ]
        return "\n\n".join(section.rstrip("\n") for section in sections) + "\n"

