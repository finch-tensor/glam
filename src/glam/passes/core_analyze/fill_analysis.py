"""Static fill inference over the aliases of a function.

Fills only come from static fills of the argument ftypes, so they hold for
every call that shares a compiled program.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from finch.algebra import StaticFill

from ...ir.glam_nodes import Access, Alias, Call, Einsum, Expression, Function, Literal
from ...ir.glam_op import EagerGlamOp
from ..logic_analyze.fill_analysis import UnknownFill
from ..passes import Pass, PassContext
from .shape_analysis import get_einsums

# A fill that differs between definitions or runs with the same ftypes.
DYNAMIC = object()


def _same_fill(left: Any, right: Any) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) and math.isnan(right):
            return True
    return bool(left == right)


@dataclass
class FillInfo:
    """Static fills of the aliases of a function."""

    # A missing alias has no fill inferred yet, and DYNAMIC has no static fill.
    fills: dict[Alias, Any]

    def get_fill(self, alias: Alias) -> Any:
        """Return the static fill of alias, or DYNAMIC if it has none."""
        return self.fills.get(alias, DYNAMIC)


def _expression_fill(expression: Expression, fills: dict[Alias, Any]) -> Any:
    """Return the fill of expression, None if an operand has none inferred yet."""
    match expression:
        case Literal(value):
            return value
        case Access(tns, _):
            return fills.get(tns)
        case Call(Literal(op), args):
            arg_fills = [_expression_fill(arg, fills) for arg in args]
            if any(fill is None for fill in arg_fills):
                return None
            if isinstance(op, EagerGlamOp):
                # Eager ops may ignore some operands, such as the size of full,
                # so operands without a static fill are passed as unknown.
                fill = op.infer_fill_value_from_args(
                    tuple(
                        UnknownFill() if fill is DYNAMIC else StaticFill(fill)
                        for fill in arg_fills
                    )
                )
                return fill.value if isinstance(fill, StaticFill) else DYNAMIC
            if any(fill is DYNAMIC for fill in arg_fills):
                return DYNAMIC
            return op(*arg_fills)
        case _:
            return DYNAMIC


def _einsum_fill(einsum: Einsum, fills: dict[Alias, Any]) -> Any:
    fill = _expression_fill(einsum.arg, fills)
    if fill is None or fill is DYNAMIC:
        return fill
    reduces = bool(einsum.arg.get_idxs() - set(einsum.idxs))
    # Reducing a fill over a dimension keeps it only when f is idempotent on it.
    if reduces and not _same_fill(einsum.op.val(fill, fill), fill):
        return DYNAMIC
    return fill


def compute_fills(function: Function, args: tuple[Any, ...]) -> FillInfo:
    """Infer the static fill of every alias, ignoring control flow.

    A fill is static only when every definition of the alias agrees on it.
    """
    fills: dict[Alias, Any] = {}
    for alias, tensor in zip(function.args, args, strict=True):
        fill = tensor.ftype.fill_value
        fills[alias] = fill.value if isinstance(fill, StaticFill) else DYNAMIC

    einsums = get_einsums(function.body.bodies)
    changed = True
    while changed:
        changed = False
        for einsum in einsums:
            fill = _einsum_fill(einsum, fills)
            if fill is None:
                continue
            known = fills.get(einsum.tns)
            if known is None:
                merged = fill
            elif known is DYNAMIC or fill is DYNAMIC:
                merged = DYNAMIC
            elif _same_fill(known, fill):
                merged = known
            else:
                merged = DYNAMIC
            if merged is not known:
                fills[einsum.tns] = merged
                changed = True
    return FillInfo(fills)


class StaticFillAnalysisPass(Pass[Function]):
    """Pass that records the static fills of a function's aliases."""

    def run(self, program: Function, context: PassContext) -> Function:
        assert context.args is not None
        context.set_result(self, compute_fills(program, context.args))
        return program
