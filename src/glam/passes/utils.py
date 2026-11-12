"""Helpers shared by the passes: indices, reduction inits, and shapes
of Einsums and their expressions, and helpers for rewriting kernel blocks."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Set
from dataclasses import replace
from typing import Any, TypeVar

import numpy as np
from finch.algebra import (
    FType,
    TensorFType,
    ftype,
    return_type,
    ffuncs,
    init_value,
    is_annihilator,
    is_dynamic,
    is_identity,
    np_dtype,
    promote_type,
)
from finch.symbolic import gensym
from finch.tensor import FiberTensorFType

from ..ir.core_nodes import (
    Access,
    Alias,
    PointwiseCall,
    Einsum,
    Expression,
    FixpointLoop,
    IfElse,
    Index,
    Literal,
    Node,
    While,
    FunctionCall,
    SIZE,
    TENSOR,
)
from ..ir.formats import fiber_ftype, level_names
from ..ir.operators import index_of

T = TypeVar("T")

INIT_ARG_ALIAS_PREFIX = "init_arg"

# The format of the extent size(X, k) binds.
SIZE_FORMAT = fiber_ftype((), np.int64(0))


def expression_idxs(expression: Expression) -> tuple[Index, ...]:
    """The indices of expression, in order of first appearance."""
    match expression:
        case Literal() | Alias():
            return ()
        case Access(_, idxs):
            if not all(isinstance(idx, Index) for idx in idxs):
                raise NotImplementedError("Tensors can only be accessed with indices")
            return idxs
        case PointwiseCall(_, args):
            return tuple(
                dict.fromkeys(idx for arg in args for idx in expression_idxs(arg))
            )
        case _:
            raise NotImplementedError(
                f"Cannot find the indices of {type(expression).__name__}"
            )


def reduced_idxs(statement: Einsum) -> tuple[Index, ...]:
    """The indices statement reduces over: those of its arg it doesn't write."""
    return tuple(
        idx for idx in expression_idxs(statement.arg) if idx not in statement.idxs
    )


def expression_reads(expression: Expression) -> tuple[Alias, ...]:
    """The aliases expression reads, in order of first appearance."""
    match expression:
        case Access(tns, idxs):
            # The positions of a slice read scalars.
            reads = (alias for idx in idxs for alias in expression_reads(idx))
            return tuple(dict.fromkeys((tns, *reads)))
        case Alias():
            return (expression,)
        case PointwiseCall(_, args):
            return tuple(
                dict.fromkeys(alias for arg in args for alias in expression_reads(arg))
            )
        case _:
            return ()


def nested_statements(bodies: tuple[Node, ...]) -> list[Node]:
    """The statements of bodies and of the loops and branches nested in
    them."""
    statements: list[Node] = []
    for statement in bodies:
        statements.append(statement)
        match statement:
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                statements.extend(nested_statements(loop_bodies))
            case IfElse(_, if_bodies, else_bodies):
                statements.extend(nested_statements(if_bodies))
                statements.extend(nested_statements(else_bodies))
    return statements


def clone(bodies: tuple[Node, ...]) -> tuple[Node, ...]:
    """Return new statements equal to bodies, so no statement appears twice."""
    statements: list[Node] = []
    for statement in bodies:
        match statement:
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                statements.append(replace(statement, bodies=clone(loop_bodies)))
            case IfElse(_, if_bodies, else_bodies):
                statements.append(
                    replace(
                        statement,
                        if_bodies=clone(if_bodies),
                        else_bodies=clone(else_bodies),
                    )
                )
            case _:
                statements.append(replace(statement))
    return tuple(statements)


def expression_accesses(expression: Expression) -> list[Access]:
    """The accesses of expression, in order of appearance."""
    match expression:
        case Access():
            return [expression]
        case PointwiseCall(_, args):
            return [access for arg in args for access in expression_accesses(arg)]
        case _:
            return []


def masked_write(statement: Node) -> tuple[Expression, Expression] | None:
    """The condition and value of a masked write X[idxs] = where(cond, val,
    X[idxs]), which writes val only where cond holds, and None for any other
    statement. Neither cond nor val may read X, and cond reads at least one
    of idxs, so that it is checked inside a loop."""
    match statement:
        case Einsum(
            Literal(op),
            tns,
            idxs,
            PointwiseCall(Literal(where), (cond, val, Access() as fallback)),
        ) if (
            op is ffuncs.overwrite
            and not statement.is_store
            and where is ffuncs.where
            and fallback == Access(tns, idxs)
            and tns not in (*expression_reads(cond), *expression_reads(val))
            and expression_idxs(cond) # the condition needs to be indexable inside the loop
        ):
            return cond, val
    return None


def statement_reads(statement: Einsum) -> tuple[Alias, ...]:
    """The aliases statement reads, in order of first appearance. In-place
    updates and stores read the alias they write, and tensor value inits read
    its shape."""
    match statement:
        case Einsum(_, tns, idxs, arg) if statement.is_store:
            reads = (alias for val in (*idxs, arg) for alias in expression_reads(val))
            return tuple(dict.fromkeys((tns, *reads)))
        case Einsum(_, tns, _, arg) if statement.is_inplace or statement.is_tensor_value_init:
            return tuple(dict.fromkeys((tns, *expression_reads(arg))))
        case Einsum(_, _, _, arg):
            return expression_reads(arg)


def block_arguments(
    statements: Iterable[Einsum], produces: Iterable[Alias]
) -> tuple[Alias, ...]:
    """The aliases statements read before defining them, followed by the
    aliases in produces which they don't define."""
    defined: set[Alias] = set()
    arguments: dict[Alias, None] = {}
    for body in statements:
        for alias in statement_reads(body):
            if alias not in defined:
                arguments.setdefault(alias)
        defined.add(body.tns)
    for alias in produces:
        if alias not in defined:
            arguments.setdefault(alias)
    return tuple(arguments)


def element_type(expression: Expression, types: Mapping[Alias, FType]) -> FType:
    """The element type of expression, given the element types of aliases."""
    match expression:
        case Literal(value):
            return ftype(value)
        case Access(tns, _):
            return types[tns]
        case Alias():
            return types[expression]
        case PointwiseCall(Literal(op), args):
            return return_type(op.ftype, *(element_type(arg, types) for arg in args))
        case _:
            raise NotImplementedError(
                f"Cannot infer the type of {type(expression).__name__}"
            )


def scalar_format(
    expression: Expression, formats: Mapping[Alias, TensorFType]
) -> FiberTensorFType:
    """The format of a scalar which expression defines, filled with zero of
    the element type of expression."""
    types = {alias: fmt.element_type for alias, fmt in formats.items()}
    return fiber_ftype((), np_dtype(element_type(expression, types)).type(0))


def reduction_init(
    statement: Einsum, ftypes: Mapping[Alias, TensorFType]
) -> Any:
    """The init of a reducing Einsum, the identity of its op for the element
    type of the alias it writes, and None for the other statements."""
    if (
        statement.is_store
        or statement.is_inplace
        or not reduced_idxs(statement)
    ):
        return None
    return init_value(statement.op.val.ftype, ftypes[statement.tns].element_type)


def define_extent(
    source: Alias, k: int, formats: dict[Alias, TensorFType], prefix: str = INIT_ARG_ALIAS_PREFIX
) -> tuple[FunctionCall, Access]:
    """The statement binding a fresh scalar to the extent of dimension k of
    source, and the scalar. Its format is added to formats."""
    alias = Alias(gensym(prefix))
    formats[alias] = SIZE_FORMAT
    return FunctionCall(alias, Literal(SIZE), (source, Literal(k))), Access(alias, ())


def create_like(
    tns: Alias, source: Alias, formats: dict[Alias, TensorFType]
) -> list[Node]:
    """The statements creating tns with the shape of source: the extents of
    source, then the creation."""
    statements: list[Node] = []
    extents = []
    for k in range(formats[source].ndim):
        definition, extent = define_extent(source, k, formats)
        statements.append(definition)
        extents.append(extent)
    statements.append(FunctionCall(tns, Literal(TENSOR), tuple(extents)))
    return statements


def is_permutation(perm: tuple[int, ...], ndim: int) -> bool:
    """Whether perm reorders the ndim axes of a tensor, other than leaving
    them in place."""
    return sorted(perm) == list(range(ndim)) and perm != tuple(range(ndim))


def make_transpose(tns: Alias, source: Alias, perm: tuple[int, ...]) -> FunctionCall:
    """tns = transpose(source, perm), where axis d of tns is axis perm[d] of
    source."""
    return FunctionCall(
        tns, Literal("transpose"), (source, *(Literal(axis) for axis in perm))
    )


def transpose_perm(call: FunctionCall) -> tuple[int, ...]:
    """The perm of the transpose or has_transpose call."""
    return tuple(arg.val for arg in call.args[1:])


def is_dense_sparse_list(fmt: TensorFType) -> bool:
    """Whether fmt is a Dense(SparseList) matrix, the format the custom
    kernels take."""
    return (
        isinstance(fmt, FiberTensorFType)
        and level_names(fmt) == ("Dense", "SparseList")
    )


def get_op_from_einsum(
    statement: Einsum, init: Any, ftypes: Mapping[Alias, TensorFType]
) -> Any:
    """The op statement writes its tensor with; init is the init of a reducing
    Einsum. Pointwise Einsums store into a fresh tensor, with init_write of its
    fill, or overwrite when the fill is dynamic. Masked writes keep the
    entries they skip, so they overwrite."""
    if (
        statement.is_inplace
        or init is not None
        or masked_write(statement) is not None
    ):
        return statement.op.val
    fill = ftypes[statement.tns].fill_value
    if is_dynamic(fill):
        return ffuncs.overwrite
    return ffuncs.init_write(fill.value)


def _expression_dims(
    expression: Expression,
    op: Callable[[T | None, T | None], T | None],
    dim_bindings: Mapping[Alias, tuple[T | None, ...]],
) -> dict[Index, T | None]:
    match expression:
        case Access(tns, idxs):
            return dict(zip(idxs, dim_bindings[tns], strict=True))
        case PointwiseCall(_, args):
            dims: dict[Index, T | None] = {}
            for arg in args:
                for idx, dim in _expression_dims(arg, op, dim_bindings).items():
                    dims[idx] = op(dims[idx], dim) if idx in dims else dim
            return dims
        case _:
            return {}


def statement_dims(
    statement: Einsum,
    op: Callable[[T | None, T | None], T | None],
    dim_bindings: Mapping[Alias, tuple[T | None, ...]],
) -> tuple[T | None, ...]:
    """Combine the dimensions statement writes with op. Dimensions the arg
    lacks are None."""
    dims = _expression_dims(statement.arg, op, dim_bindings)
    if statement.is_inplace or statement.is_tensor_value_init:
        current = dim_bindings[statement.tns]
        for idx, dim in zip(statement.idxs, current, strict=True):
            dims[idx] = op(dims[idx], dim) if idx in dims else dim
    return tuple(dims.get(idx) for idx in statement.idxs)


def merge_dim_type(d1: FType | None, d2: FType | None) -> FType | None:
    if d1 and d2:
        return promote_type(d1, d2)
    return d1 or d2


def shape_vars(
    bodies: Iterable[Einsum], arguments: Mapping[Alias, TensorFType]
) -> dict[Alias, tuple[Index | None, ...]]:
    """Name the dimensions of the arguments and of the aliases bodies define,
    so dimensions which must be equal share a name. Dimensions which may be
    broadcast are None."""
    groups: dict[Index | None, set[Index | None]] = {}
    dim_bindings: dict[Alias, tuple[Index | None, ...]] = {}
    for alias, tns in arguments.items():
        idxs = tuple(Index(f"{alias.name}_i_{n}") for n in range(tns.ndim))
        for idx in idxs:
            groups[idx] = {idx}
        dim_bindings[alias] = idxs

    def merge(dim1: Index | None, dim2: Index | None) -> Index | None:
        if dim1 is None or dim2 is None:
            if dim1 is not None or dim2 is not None:
                groups[dim1 if dim2 is None else dim2].add(None)
            return dim1 if dim2 is None else dim2
        if groups[dim1] is groups[dim2]:
            return dim1
        if len(groups[dim1]) < len(groups[dim2]):
            dim1, dim2 = dim2, dim1
        groups[dim1].update(groups[dim2])
        for idx in groups[dim2]:
            groups[idx] = groups[dim1]
        return dim1

    for body in bodies:
        # A store writes a tensor whose shape is already known.
        if body.is_store:
            continue
        dims = statement_dims(body, merge, dim_bindings)
        if body.tns in dim_bindings:
            for dim1, dim2 in zip(dims, dim_bindings[body.tns], strict=True):
                merge(dim1, dim2)
        else:
            dim_bindings[body.tns] = dims

    group_names: dict[int, Index | None] = {}
    for group in groups.values():
        if None in group:
            group_names[id(group)] = None
        elif id(group) not in group_names:
            group_names[id(group)] = Index(f"i_{len(group_names)}")

    return {
        alias: tuple(
            group_names[id(groups[idx])] if idx is not None else None for idx in idxs
        )
        for alias, idxs in dim_bindings.items()
    }


# The statements of a kernel block.
Statements = tuple[Einsum, ...]


def _accesses(expression: Expression, alias: Alias) -> list[Access]:
    return [access for access in expression_accesses(expression) if access.tns == alias]


def single_reader(bodies: Statements, live_out: Set[Alias], k: int) -> int | None:
    """The position of the one statement of a kernel block which reads the
    alias that statement k defines, if the definition can be moved to that
    read. live_out holds the aliases live at the end of the block.

    The alias must appear only in the definition and in one read of a later
    statement, which accesses it with the indices it is defined with, and it
    must not be live out. Nothing in between may overwrite what the
    definition reads.
    """
    definition = bodies[k]
    alias = definition.tns
    if not isinstance(definition, Einsum) or definition.is_store or alias in live_out:
        return None
    if _accesses(definition.arg, alias):
        return None
    uses: list[int] = []
    for m, body in enumerate(bodies):
        if m == k:
            continue
        if body.is_store:
            # A store reads only scalars and slices, so nothing is inlined
            # into it.
            if alias in statement_reads(body):
                return None
            continue
        uses += [m] * (len(_accesses(body.arg, alias)) + (body.tns == alias))
    match uses:
        case [m] if m > k and bodies[m].tns != alias:
            pass
        case _:
            return None
    if _accesses(bodies[m].arg, alias) != [Access(alias, definition.idxs)]:
        return None
    reads = set(expression_reads(definition.arg))
    if any(body.tns in reads for body in bodies[k + 1 : m]):
        return None
    return m


def substitute(expression: Expression, access: Access, value: Expression) -> Expression:
    """Replace each access in expression with value. The access an index_of
    reads only gives its position, so it is only replaced by another access."""
    match expression:
        case Access() if expression == access:
            return value
        case PointwiseCall(Literal(op), _) if op is index_of and not isinstance(value, Access):
            return expression
        case PointwiseCall(op, args):
            return PointwiseCall(op, tuple(substitute(arg, access, value) for arg in args))
        case _:
            return expression


def rename(expression: Expression, renames: Mapping[Alias, Alias]) -> Expression:
    match expression:
        case Alias():
            return renames.get(expression, expression)
        case Access(tns, idxs):
            return Access(
                renames.get(tns, tns), tuple(rename(idx, renames) for idx in idxs)
            )
        case PointwiseCall(op, args):
            return PointwiseCall(op, tuple(rename(arg, renames) for arg in args))
        case _:
            return expression


def rename_reads(statement: Node, renames: Mapping[Alias, Alias]) -> Node:
    """statement, reading the aliases renames maps instead of its keys."""
    match statement:
        case Einsum(_, _, idxs, arg):
            return replace(
                statement,
                idxs=tuple(rename(idx, renames) for idx in idxs),
                arg=rename(arg, renames),
            )
        case FunctionCall(_, _, args):
            return replace(statement, args=tuple(rename(arg, renames) for arg in args))
        case Expression():
            return rename(statement, renames)
        case _:
            return statement


# The metadata key of a statement after which the alias it writes holds the
# value of the alias the key maps to.
PREVIOUS_VALUE = "previous_value"

# The dimensions of the tensors which are swapped: vectors and matrices.
SWAPPED_NDIMS = (1, 2)

# The metadata key naming the arguments whose transposes the caller provides,
# which are then the only tensors read through a transpose.
PUSH_PULL_TRANSPOSES = "push_pull_transposes"


def is_identity_copy(
    statement: Node, formats: Mapping[Alias, TensorFType]
) -> bool:
    """Whether statement copies an alias into another of the same format."""
    match statement:
        case Einsum(Literal(op), tns, idxs, Access(source, source_idxs)):
            return (
                op is ffuncs.overwrite
                and not statement.is_store
                and source != tns
                and source_idxs == idxs
                and len(set(idxs)) == len(idxs)
                and formats[tns] == formats[source]
            )
        case _:
            return False


def flatten_operands(call: PointwiseCall) -> tuple[Expression, ...]:
    """The args of call, with nested calls of the same op flattened, e.g.
    and(and(x, y), z) gives (x, y, z)."""
    return tuple(
        operand
        for arg in call.args
        for operand in (
            flatten_operands(arg)
            if isinstance(arg, PointwiseCall) and arg.op == call.op
            else (arg,)
        )
    )


def operand_fill(operand: Expression, formats: Mapping[Alias, TensorFType]) -> Any:
    """The value of operand where the tensors it reads hold their fill, or
    None if a tensor it reads has a dynamic fill."""
    match operand:
        case Literal(val):
            return val
        case Access(tns, _):
            fill = formats[tns].fill_value
            return None if is_dynamic(fill) else fill.value
        case PointwiseCall(Literal(op), args):
            fills = [operand_fill(arg, formats) for arg in args]
            return None if any(fill is None for fill in fills) else op(*fills)
        case _:
            return None


def _is_distinct_access(operand: Expression) -> bool:
    """Whether operand is an access of distinct indices."""
    return isinstance(operand, Access) and len(set(operand.idxs)) == len(operand.idxs)


def negated_access(
    operand: Expression, formats: Mapping[Alias, TensorFType]
) -> Access | None:
    """The access B[idxs] of a boolean B of distinct indices which operand,
    not B[idxs], negates, or None."""
    match operand:
        case PointwiseCall(Literal(op), (Access(tns, _) as access,)) if (
            op is ffuncs.logical_not
            and _is_distinct_access(access)
            and np_dtype(formats[tns].element_type) == np.bool_
        ):
            return access
    return None


def operand_groups(
    statement: Einsum, formats: Mapping[Alias, TensorFType]
) -> frozenset[Access] | None:
    """The operands of statement which read an index and have fill 1_S, or
    None unless each other operand which reads an index has fill 0_S. Each
    must be an access of distinct indices, or the negation of one of a
    boolean when g is and. 1_S is checked first, so an
    operand whose fill is both, as 0.0 for += of +, is merged by union. An
    overwrite has no f, so 0_S is only the annihilator of g."""
    f = statement.op.val
    g = statement.arg.op.val
    ones = []
    for operand in flatten_operands(statement.arg):
        if not expression_idxs(operand):
            continue
        if not _is_distinct_access(operand) and not (
            g is ffuncs.logical_and and negated_access(operand, formats)
        ):
            return None
        fill = operand_fill(operand, formats)
        if fill is None:
            return None
        if is_identity(g.ftype, fill):
            ones.append(operand)
        elif not (
            is_annihilator(g.ftype, fill)
            and (f is ffuncs.overwrite or is_identity(f.ftype, fill))
        ):
            return None
    return frozenset(ones)
