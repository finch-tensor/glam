"""Lower semiring reductions through a short-circuit scalar.

A reduction A[out] f= g(...) where f and g form a semiring, whose reduced
indices are its innermost loops, accumulates each output entry in a
Finch.ShortCircuitScalar initialized to the identity of f. Finch exits the
reduced loops early once the scalar holds an annihilator of f:

    for out...
        s .= val1
        for reduced...
            s[] f= g(...)
        A[out] f= s[]

Finch only checks for the annihilator while stepping through sparse levels,
so dense reduced loops still run in full.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from finch import finch_notation as ntn
from finch.algebra import FType, StaticFill, ffuncs
from finch.tensor import ShortCircuitScalarFType

from ...ir.core_nodes import Call, Einsum, Index
from ...ir.semirings import SEMIRINGS
from ...passes.core_optimize.loop_ordering import LOOP_ORDER
from ...passes.utils import reduced_idxs


def split_loop_order(
    statement: Einsum,
) -> tuple[tuple[Index, ...], tuple[Index, ...]] | None:
    """The loop order of statement split into the loops over its output and
    the reduced loops inside them, or None if a reduced loop encloses an
    output loop."""
    order = statement.get_metadata(LOOP_ORDER)
    reduced = reduced_idxs(statement)
    if order is None or not reduced:
        return None
    outer, inner = order[: -len(reduced)], order[-len(reduced) :]
    if set(inner) != set(reduced):
        return None
    return tuple(outer), tuple(inner)


def short_circuit_ftype(
    statement: Einsum, init: Any, element_type: FType
) -> ShortCircuitScalarFType | None:
    """The type of the scalar statement reduces through, or None if it is not
    a semiring reduction that can short-circuit."""
    match statement:
        case Einsum(op, _, _, Call(g, _)) if (
            init is not None
            and op.val is not ffuncs.overwrite
            and (op.val, g.val) in SEMIRINGS
            and split_loop_order(statement) is not None
        ):
            return ShortCircuitScalarFType(StaticFill(init), element_type)
    return None


def reduce_through_scalar(
    declare: ntn.NotationStatement,
    reduced_loops: Callable[[ntn.NotationStatement], ntn.NotationStatement],
    scalar: ntn.Slot,
    freeze: ntn.NotationStatement,
    out: ntn.Access,
    op: ntn.Literal,
    arg: ntn.NotationExpression,
) -> ntn.Block:
    """The body of the output loops: reset the scalar, reduce arg into it in
    the reduced loops, then fold it into out."""
    reduce = ntn.Increment(ntn.Access(scalar, ntn.Update(op), ()), arg)
    result = ntn.Unwrap(ntn.Access(scalar, ntn.Read(), ()))
    return ntn.Block(
        (declare, reduced_loops(reduce), freeze, ntn.Increment(out, result))
    )
