"""Lower semiring reductions through a short-circuit scalar.

A reduction A[out] f= g(...) where <f,g,val1,val2> form a semiring.
Since val1 is the annihlator for g, we can lower semiring loops
efficiently using Finch.ShortCircuitScalar initialized to val1.

This allows Finch to exit the reduced loops early once the scalar 
holds an annihilator of f. The rewrite will produce:

    for ...
        s .= val1
        for ...
            s[] f= g(...)
        A[...] = s[]
"""

from __future__ import annotations

from typing import Any

from finch.algebra import FType, StaticFillFType, ffuncs

from ...backend.short_circuit_scalar import ShortCircuitScalarFType
from ...ir.core_nodes import PointwiseCall, Einsum, Index
from ...ir.semirings import SEMIRINGS
from ...passes.utils import reduced_idxs


def split_loop_order(
    statement: Einsum, order: tuple[Index, ...]
) -> tuple[tuple[Index, ...], tuple[Index, ...]]:
    """The loop order of an eligible statement split into the loops over its
    output and the reduced loops inside them."""
    n = len(reduced_idxs(statement))
    return tuple(order[:-n]), tuple(order[-n:])


def is_short_circuit_eligible(
    statement: Einsum, init: Any, order: tuple[Index, ...]
) -> bool:
    """Whether statement is a semiring reduction that can short-circuit. Its
    reduced indices must be the innermost loops of order."""
    match statement:
        case Einsum(op, _, _, PointwiseCall(g, _)):
            reduced = reduced_idxs(statement)
            return (
                init is not None
                and op.val is not ffuncs.overwrite
                and (op.val, g.val) in SEMIRINGS
                and len(reduced) > 0
                and set(order[-len(reduced) :]) == set(reduced)
            )
    return False


def short_circuit_ftype(init: Any, element_type: FType) -> ShortCircuitScalarFType:
    """The type of the scalar an eligible statement reduces through."""
    return ShortCircuitScalarFType(StaticFillFType(element_type(init)), element_type)
