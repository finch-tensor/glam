"""Helpers shared by the passes: indices, element types, fills, and shapes of
Einsums and their expressions, and helpers for rewriting kernel blocks."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Set
from typing import Any, TypeVar

from finch.algebra import (
    AbstractFill,
    FType,
    TensorFType,
    apply_fill,
    as_fill,
    ffuncs,
    ftype,
    is_dynamic,
    promote_type,
    return_type,
)

from ..ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    Index,
    Literal,
)
from ..ir.glam_op import EagerGlamOp

T = TypeVar("T")


def expression_idxs(expression: Expression) -> tuple[Index, ...]:
    """The indices of expression, in order of first appearance."""
    match expression:
        case Literal():
            return ()
        case Access(_, idxs):
            if not all(isinstance(idx, Index) for idx in idxs):
                raise NotImplementedError("Tensors can only be accessed with indices")
            return idxs
        case Call(_, args):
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
        case Access(tns, _):
            return (tns,)
        case Call(_, args):
            return tuple(
                dict.fromkeys(alias for arg in args for alias in expression_reads(arg))
            )
        case _:
            return ()


def expression_accesses(expression: Expression) -> list[Access]:
    """The accesses of expression, in order of appearance."""
    match expression:
        case Access():
            return [expression]
        case Call(_, args):
            return [access for arg in args for access in expression_accesses(arg)]
        case _:
            return []


def block_arguments(
    statements: Iterable[Einsum], produces: Iterable[Alias]
) -> tuple[Alias, ...]:
    """The aliases statements read before defining them, followed by the
    aliases in produces which they don't define."""
    defined: set[Alias] = set()
    arguments: dict[Alias, None] = {}
    for body in statements:
        # An in-place update reads the alias it updates.
        reads = expression_reads(body.arg)
        if body.is_inplace:
            reads = (body.tns, *reads)
        for alias in reads:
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
        case Call(Literal(op), args):
            arg_types = tuple(element_type(arg, types) for arg in args)
            if isinstance(op, EagerGlamOp):
                return op.element_type(arg_types)
            return return_type(op.ftype, *arg_types)
        case _:
            raise NotImplementedError(
                f"Cannot infer the type of {type(expression).__name__}"
            )


def _reduce_fill(op: Any, init: Any, arg_fill: Any) -> Any:
    init = as_fill(init)
    # An overwrite reduction's background is the argument's background when
    # the init is not compile-time data.
    if is_dynamic(init) and op is ffuncs.overwrite:
        return arg_fill
    return init


def _expression_fill(expression: Expression, fills: Mapping[Alias, Any]) -> Any:
    """The fill of expression, given the fills of aliases."""
    match expression:
        case Literal(value):
            return value
        case Access(tns, _):
            return fills[tns]
        case Call(Literal(op), args):
            return apply_fill(op, *(_expression_fill(arg, fills) for arg in args))
        case _:
            raise NotImplementedError(
                f"Cannot infer the fill of {type(expression).__name__}"
            )


def statement_fill(
    statement: Einsum, init: Any, fills: Mapping[Alias, Any]
) -> AbstractFill:
    """The fill of the alias statement writes; init is the init of a reducing
    Einsum."""
    arg_fill = _expression_fill(statement.arg, fills)
    match statement:
        case Einsum(Literal(op), tns, _, _) if statement.is_inplace:
            return as_fill(_reduce_fill(op, fills[tns], arg_fill))
        case Einsum(Literal(op), _, _, _) if init is not None:
            return as_fill(_reduce_fill(op, init, arg_fill))
        case _:
            return as_fill(arg_fill)


def get_op_from_einsum(
    statement: Einsum, init: Any, ftypes: Mapping[Alias, TensorFType]
) -> Any:
    """The op statement writes its tensor with; init is the init of a reducing
    Einsum. Pointwise Einsums store into a fresh tensor, with init_write of its
    fill, or overwrite when the fill is dynamic."""
    if statement.is_inplace or init is not None:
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
        case Call(_, args):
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
    if statement.is_inplace:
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
    if not isinstance(definition, Einsum) or alias in live_out:
        return None
    if _accesses(definition.arg, alias):
        return None
    uses: list[int] = []
    for m, body in enumerate(bodies):
        if m != k:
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
    """Replace each access in expression with value."""
    match expression:
        case Access() if expression == access:
            return value
        case Call(op, args):
            return Call(op, tuple(substitute(arg, access, value) for arg in args))
        case _:
            return expression
