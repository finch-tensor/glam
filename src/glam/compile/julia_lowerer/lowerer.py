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
    ALLOCATE,
    AssemblyNode,
    Break,
    Construct,
    Function,
    IfElse,
    OpaqueFinchKernel,
    Release,
    Return,
    Scalar,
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

# The value of the 0-d tensor t, which a kernel takes as a Finch.Scalar.
function glam_scalar_value(t)
    val = t.lvl.val
    return isempty(val) ? Finch.fill_value(t) : val[1]
end

# Store the value of the Finch.Scalar s, which a kernel ran on, in the 0-d
# tensor t it stands for.
function glam_scalar_store!(t, s)
    val = t.lvl.val
    isempty(val) ? push!(val, s.val) : (val[1] = s.val)
    return t
end
"""

# The placeholder of a 0-d argument of a Finch kernel, an ElementLevel tensor,
# with its fill and element type.
_SCALAR_PLACEHOLDER = re.compile(
    r"^(?P<indent>\s*)(?P<var>v\d+) = "
    r"Finch\.Tensor\(Finch\.ElementLevel\((?P<fill>[^,]+), (?P<elem>\w+)\[\]\)\)$"
)


def scalarize_kernel(jl_code: str, func_name: str) -> str:
    """jl_code, the source of the Finch kernel func_name, with its 0-d tensor
    arguments taken as Finch.Scalar.

    Finch keeps a Finch.Scalar in a local variable inside the loops of a
    kernel, but reads and writes the value of a 0-d ElementLevel tensor in
    memory on every iteration, which keeps a reduction into it, such as a
    count, from running at the speed of the loop. The kernel is compiled as
    func_name_scalars, on Finch.Scalar placeholders, and func_name wraps it:
    it copies each 0-d argument into a Finch.Scalar, calls the kernel, stores
    the values back, and returns the 0-d tensors in place of the scalars."""
    lines = jl_code.split("\n")
    scalars = []
    for k, line in enumerate(lines):
        match = _SCALAR_PLACEHOLDER.match(line)
        if match is None:
            continue
        indent, var, fill, elem = match.group("indent", "var", "fill", "elem")
        scalars.append((var, fill, elem))
        lines[k] = f"{indent}{var} = Finch.Scalar{{{fill}, {elem}}}({fill})"
    if not scalars:
        return jl_code
    header = re.compile(rf"function {re.escape(func_name)}\((?P<params>[^)]*)\)")
    inner = f"{func_name}_scalars"
    params = None
    for k, line in enumerate(lines):
        match = header.search(line)
        if match is not None:
            params = [param.strip() for param in match.group("params").split(",")]
            lines[k] = (
                f"{line[: match.start()]}function {inner}("
                f"{line[match.start('params'):]}"
            )
            break
    if params is None:
        return jl_code
    wrapped = {var: f"glam_s_{var}" for var, _, _ in scalars}
    call = ", ".join(wrapped.get(param, param) for param in params)
    unwrap = "x"
    for var, scalar in wrapped.items():
        unwrap = f"x === {scalar} ? {var} : {unwrap}"
    wrapper = [
        f"function {func_name}({', '.join(params)})",
        *(
            f"{TAB}{wrapped[var]} = "
            f"Finch.Scalar{{{fill}, {elem}}}(glam_scalar_value({var}))"
            for var, fill, elem in scalars
        ),
        f"{TAB}glam_results = {inner}({call})",
        *(
            f"{TAB}glam_scalar_store!({var}, {scalar})"
            for var, scalar in wrapped.items()
        ),
        f"{TAB}return map(x -> {unwrap}, glam_results)",
        "end",
    ]
    return "\n".join([*lines, "", *wrapper])

# Names an alias must not shadow in the driver function.
RESERVED_NAMES = frozenset(
    {
        "baremodule", "begin", "break", "catch", "const", "continue", "do",
        "else", "elseif", "end", "export", "false", "finally", "for",
        "function", "global", "if", "import", "let", "local", "macro",
        "module", "quote", "return", "struct", "true", "try", "using",
        "while", "Finch", "Int", "error", "fill", "zeros", "first_arg",
        "finch_size", "glam_transpose", "glam_has_transpose",
        "glam_dimension_size", "glam_size", "glam_child_positions",
        "glam_diagonal", "glam_arange", "glam_outdegree", "glam_nnz", "glam_count_nnz", "glam_row_lengths!", "glam_pool", "glam_acquire", "glam_args",
        "glam_results", "GLAM_POOLS", "GLAM_POOL_CAPACITY", "glam_call",
        "glam_register_transposes!", "GLAM_TRANSPOSES", "GLAM_PROVIDED",
        "glam_scalar_value", "glam_scalar_store!",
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


def _level_alloc_str(
    level_ftype: Any, dims: tuple[str, ...], pos: str, undef: bool = False
) -> str:
    """Julia source for the level level_ftype.construct(dims, pos=pos) after
    conversion to Julia. Given undef, values are left uninitialized."""
    match level_ftype:
        case ElementLevelFType():
            elem_t = _leaf_type_str(level_ftype.element_type)
            fill = _julia_literal(level_ftype.fill_value)
            if undef:
                return f"Finch.ElementLevel({fill}, Vector{{{elem_t}}}(undef, {pos}))"
            return f"Finch.ElementLevel({fill}, fill({elem_t}({fill}), {pos}))"
        case DenseLevelFType():
            child = _level_alloc_str(
                level_ftype.lvl_t, dims[1:], _mul(pos, dims[0]), undef
            )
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
            # Never undef: Finch takes the values at positions the byte map
            # does not hold to be its fill already. A declare only resets the
            # positions it held, and an assemble only fills storage it grows,
            # so values allocated undef would be folded into as they are.
            child = _level_alloc_str(level_ftype.lvl_t, dims[1:], child_pos)
            return (
                f"Finch.SparseByteMapLevel({child}, {dims[0]}, "
                f"{_plus_one(pos_t, _succ(pos))}, zeros(Bool, {child_pos}), "
                f"{_plus_one(pos_t, '0')})"
            )
        case SparseHashLevelFType():
            # Finch 1.8's SparseHashLevel{Ti}(lvl, shape, subtables,
            # pos_multiplier, ptr, tbl_ctrl, tbl, key, perm, tbl_count): one
            # subtable, Finch's shared multiplier, and an empty table. ptr
            # holds an empty range per parent, as a frozen level holds it, and
            # key records are (parent, index, state byte). Finch 1.8 has no
            # single-writer parameter, so level_ftype.single_writer is unused.
            pos_t = _leaf_type_str(level_ftype.position_type)
            dim_t = _leaf_type_str(level_ftype.dimension_type)
            child = _level_alloc_str(level_ftype.lvl_t, dims[1:], "0")
            return (
                f"Finch.SparseHashLevel{{{dim_t}}}({child}, {dims[0]}, 1, "
                f"Finch.SPARSE_HASH_POS_MULTIPLIER, "
                f"{_plus_one(pos_t, _succ(pos))}, UInt8[], {pos_t}[], "
                f"Tuple{{{pos_t},{dim_t},UInt8}}[], {pos_t}[], zeros(Int, 1))"
            )
    raise NotImplementedError(
        f"Cannot allocate a {type(level_ftype).__name__} in a Julia module"
    )


def jl_alloc_str(
    ftype: TensorFType, dims: tuple[str, ...], undef: bool = False
) -> str:
    """Julia source for ftype.construct(dims) after conversion to Julia, where
    dims are Julia expressions for the extents. Given undef, the values of
    Dense levels are left uninitialized."""
    match ftype:
        case FiberTensorFType():
            return f"Finch.Tensor({_level_alloc_str(ftype.lvl_t, dims, '1', undef)})"
        case ScalarFType():
            elem_t = _leaf_type_str(ftype.element_type)
            fill = _julia_literal(ftype.fill_value)
            return f"Finch.Tensor(Finch.ElementLevel({fill}, [{elem_t}({fill})]))"
        case ShortCircuitScalarFType():
            return ftype_to_jl_constructor_str(ftype)
    raise NotImplementedError(
        f"Cannot allocate a {type(ftype).__name__} in a Julia module"
    )


def pooled(ftype: TensorFType) -> bool:
    """Whether storage of ftype is acquired from a free pool."""
    return isinstance(ftype, FiberTensorFType)


class JuliaLowerer:
    """Generate the source of a Julia module which runs a Glam Assembly
    function as its driver function.

    The arguments a kernel overwrites are acquired from the free pool of
    their format, which Release statements return storage to.
    """

    def __init__(self):
        self.names: dict[Alias, str] = {}
        # Identifiers in use, which a new alias name must avoid.
        self.taken: set[str] = set()
        self.assigned: dict[str, None] = {}
        # The index and the dimension count of the pool of each pooled
        # allocation, by its source.
        self.pools: dict[str, tuple[int, int]] = {}
        self.releases_args = False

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
            jl_code = scalarize_kernel(block.kernel.jl_code, block.kernel.func_name)
            sections.append(f"{self.kernel_header_comment(k, block)}\n{jl_code}")
        return "\n\n".join(sections)

    @staticmethod
    def pool_alloc_str(block: OpaqueFinchKernel, alias: Alias) -> str:
        """The source of the allocation of alias, in terms of dimensions d1,
        .... Its values are left uninitialized: storage reacquired from the pool
        holds stale values anyway, so each kernel declares the tensors it
        overwrites before reading them, unless it writes every entry."""
        ndim = len(block.shape_vars[alias])
        dims = tuple(f"d{axis + 1}" for axis in range(ndim))
        return jl_alloc_str(block.arguments[alias], dims, undef=True)

    def collect_pools(self, function: Function) -> None:
        """Number the pools of the arguments the kernels of function overwrite."""
        self.pools.clear()
        for block in kernels(function):
            for alias, ftype in block.arguments.items():
                if alias in block.live_args or not pooled(ftype):
                    continue
                alloc = self.pool_alloc_str(block, alias)
                if alloc not in self.pools:
                    ndim = len(block.shape_vars[alias])
                    self.pools[alloc] = (len(self.pools) + 1, ndim)
        for k, _ in self.pools.values():
            self.taken |= {f"glam_alloc_{k}", f"GLAM_POOL_{k}"}

    def pool_section(self) -> str:
        """The allocation function and the free pool of each pool."""
        lines = []
        for alloc, (k, ndim) in self.pools.items():
            dims = [f"d{axis + 1}" for axis in range(ndim)]
            lines.append(f"glam_alloc_{k}({', '.join(dims)}) = {alloc}")
            lines.append(
                f"const GLAM_POOL_{k} = glam_pool(typeof(glam_alloc_{k}"
                f"({', '.join('1' for _ in dims)})))"
            )
        return "\n".join(lines)

    def allocation(self, block: OpaqueFinchKernel, alias: Alias, dims) -> str:
        """The source of the storage of the argument alias of block overwrites."""
        ftype = block.arguments[alias]
        if not pooled(ftype):
            return jl_alloc_str(ftype, dims)
        k, _ = self.pools[self.pool_alloc_str(block, alias)]
        extents = "".join(f"{dim}, " for dim in dims)
        return f"glam_acquire(glam_alloc_{k}, GLAM_POOL_{k}, ({extents}))"

    def release(self, release: Release) -> str:
        """Release the tensor of release.tns unless the caller provided it,
        and unbind release.tns, so releasing it again does nothing."""
        self.releases_args = True
        name = self.assign(release.tns)
        return f"{name} = glam_release!({name}, glam_args)"

    def construct(self, node: Construct) -> str:
        """Bind node.tns to a new tensor of node.ftype filled with its fill,
        or to the result of the Julia kernel of node."""
        if node.kernel == ALLOCATE:
            dims = tuple(self.extent(arg) for arg in node.args)
            return f"{self.assign(node.tns)} = {jl_alloc_str(node.ftype, dims)}"
        args = [
            self.get_or_create_julia_name(arg) for arg in node.args
            if isinstance(arg, Alias)
        ]
        # The 0-based integers: the level a stored count or nnz counts, the
        # axis a size reads, or the axes of a transpose, which it takes as a
        # tuple.
        ints = [str(arg.val) for arg in node.args if isinstance(arg, Literal)]
        if node.kernel in ("glam_transpose", "glam_has_transpose"):
            ints = [f"({', '.join(ints)},)"]
        return f"{self.assign(node.tns)} = {node.kernel}({', '.join(args + ints)})"

    def kernel_call(self, block: OpaqueFinchKernel, feed: str) -> list[str]:
        """Release the dead tensors of the arguments block reallocates,
        allocate the arguments it overwrites, swap the buffers of
        block.pre_buffer_swap, then call its kernel."""
        # The tensors these aliases are still bound to are dead, so they are
        # pooled before the allocations, which can reuse them.
        lines = [f"{feed}{self.release(Release(alias))}" for alias in block.reallocated]
        args = tuple(block.arguments)
        # The kernel no longer takes the source of these swaps, so their
        # destinations take its tensor and nothing is allocated for them.
        taken = {
            dst: src for dst, src in block.pre_buffer_swap if src not in block.arguments
        }
        for dst, src in taken.items():
            name = self.get_or_create_julia_name(src)
            lines.append(f"{feed}{self.assign(dst)} = {name}")
        live = [alias for alias in args if alias in block.live_args or alias in taken]
        swaps = dict(block.pre_buffer_swap)
        for alias in args:
            if alias in block.live_args or alias in taken:
                continue
            src = swaps.get(alias)
            if src is not None:
                name = self.get_or_create_julia_name(src)
                ndim = len(block.shape_vars[alias])
                dims = tuple(f"finch_size({name}, {axis})" for axis in range(ndim))
            else:
                dims = tuple(
                    self.live_extent(block, live, idx)
                    for idx in block.shape_vars[alias]
                )
            lines.append(
                f"{feed}{self.assign(alias)} = {self.allocation(block, alias, dims)}"
            )
        for dst, src in block.pre_buffer_swap:
            if src in block.arguments:
                dst_name, src_name = self.assign(dst), self.assign(src)
                lines.append(f"{feed}{dst_name}, {src_name} = {src_name}, {dst_name}")
        # The call reads the displaced tensors, but takes nothing from the
        # pools, so they are pooled before it while still bound.
        for alias in block.displaced:
            self.releases_args = True
            name = self.get_or_create_julia_name(alias)
            lines.append(f"{feed}glam_release!({name}, glam_args)")
        call_args = [self.get_or_create_julia_name(alias) for alias in args]
        call_args += [
            f"finch_size({self.get_or_create_julia_name(args[pos])}, {axis})"
            for pos, axis in block.kernel.extents
        ]
        call = f"{block.kernel.func_name}({', '.join(call_args)})"
        produced = "".join(f"{self.assign(alias)}, " for alias in block.produced)
        lines.append(f"{feed}({produced}) = {call}")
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
            case Construct():
                return [f"{feed}{self.construct(node)}"]
            case Release():
                return [f"{feed}{self.release(node)}"]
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
        # The arguments as called with, which are never released.
        call_args = (
            [f"{TAB}glam_args = ({''.join(f'{arg}, ' for arg in args)})"]
            if self.releases_args
            else []
        )
        return "\n".join(
            [
                f"function {name}({', '.join(args)})",
                *local,
                *call_args,
                *body,
                "end",
            ]
        )

    @staticmethod
    def arg_names(function: Function) -> str:
        """The names Python passes the arguments of the driver by, in order."""
        names = "".join(f'"{alias.name}", ' for alias in function.args)
        return f"const GLAM_ARG_NAMES = ({names})"

    @staticmethod
    def wrapper(name: str) -> str:
        """The function Python calls, which registers the transposes the
        caller provided, targets[k] being sources[k] with its axes permuted by
        perms[k], for the driver called with args. The registry is emptied
        first too, in case an earlier call raised."""
        return "\n".join(
            [
                "function glam_call(sources, perms, targets, args...)",
                f"{TAB}empty!(GLAM_TRANSPOSES)",
                f"{TAB}empty!(GLAM_PROVIDED)",
                f"{TAB}glam_register_transposes!(sources, perms, targets)",
                f"{TAB}results = {name}(args...)",
                f"{TAB}empty!(GLAM_TRANSPOSES)",
                f"{TAB}empty!(GLAM_PROVIDED)",
                f"{TAB}return results",
                "end",
            ]
        )

    def __call__(self, function: Function, module_name: str) -> str:
        self.names.clear()
        self.assigned.clear()
        self.releases_args = False
        name = re.sub(r"\W", "_", str(function.name.val))
        # No alias may shadow the driver function.
        self.taken = {name}
        self.collect_pools(function)
        driver = self.driver(function, name)
        sections = [
            f"module {module_name}",
            "using Finch",
            self.arg_names(function),
            JULIA_HELPERS,
            *(kernels_file.read_text() for kernels_file in JULIA_KERNELS),
            self.kernel_section(function),
            self.pool_section(),
            driver,
            self.wrapper(name),
            "end",
        ]
        return (
            "\n\n".join(section.rstrip("\n") for section in sections if section)
            + "\n"
        )

