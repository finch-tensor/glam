"""
Symbolic interpretation of Einsum expressions under assumptions about an
operand.

An expression is evaluated by substituting what is assumed about one operand
and simplifying with finch's algebraic rewrite rules, the other operands
staying unknown. The rules use the algebraic properties of each operator, and
fold any operator applied to literals, so every operator is interpreted. The
expression has a known value when it simplifies to a literal.

An operand is a mask of an Einsum when assuming it is, or is not, its fill
makes the Einsum write a value that changes nothing, so the Einsum only does
work when the operand is not, or is, its fill.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from finch.algebra import TensorFType, ffuncs, ftype, is_dynamic, is_identity
from finch.symbolic import Chain, Fixpoint, PostWalk, Rewrite
from finch.symbolic.simplification import simplify_rules

from ...ir.core_nodes import Access, PointwiseCall, Einsum, Expression, Literal
from ..utils import expression_accesses, substitute


def _fold_where(node):
    """Fold where(true, a, b) to a, where(false, a, b) to b, and
    where(c, a, a) to a."""
    match node:
        case PointwiseCall(Literal(op), (Literal(cond), a, b)) if op is ffuncs.where:
            return a if cond else b
        case PointwiseCall(Literal(op), (_, a, b)) if op is ffuncs.where and a == b:
            return a
    return None


_simplify = Rewrite(Fixpoint(PostWalk(Chain([*simplify_rules(), _fold_where]))))

_EQUAL_OPS = (ffuncs.eq, ffuncs.equal)
_NOT_EQUAL_OPS = (ffuncs.ne, ffuncs.not_equal)


def assume_fill(expression: Expression, access: Access, fill: Any) -> Expression:
    """expression simplified assuming access is fill."""
    return _simplify(substitute(expression, access, Literal(fill)))


def assume_not_fill(expression: Expression, access: Access, fill: Any) -> Expression:
    """expression simplified assuming access is not fill. Only comparisons of
    access with fill, and access itself when it is boolean, become known."""

    def fold_comparison(node):
        match node:
            case PointwiseCall(Literal(op), (a, b)) if (a, b) in (
                (access, Literal(fill)),
                (Literal(fill), access),
            ):
                if op in _EQUAL_OPS:
                    return Literal(False)
                if op in _NOT_EQUAL_OPS:
                    return Literal(True)
        return None

    expression = Rewrite(PostWalk(fold_comparison))(expression)
    if isinstance(fill, (bool, np.bool_)):
        expression = substitute(expression, access, Literal(not fill))
    return _simplify(expression)


@dataclass(frozen=True)
class Mask:
    """An operand an Einsum only does work for when it is not fill, or when it
    is fill if when_fill."""

    access: Access
    fill: Any
    when_fill: bool

    @property
    def cond(self) -> Expression:
        """The condition under which the Einsum does work."""
        op = ffuncs.eq if self.when_fill else ffuncs.ne
        return PointwiseCall(Literal(op), (self.access, Literal(self.fill)))


def _is_noop(expression: Expression, op: Any) -> bool:
    """Whether expression is a known value that writing with op ignores."""
    return isinstance(expression, Literal) and is_identity(
        ftype(op), expression.val
    )


def einsum_masks(
    statement: Einsum, op: Any, ftypes: Mapping[Any, TensorFType]
) -> tuple[Mask, ...]:
    """The masks of statement, which writes its tensor with op."""
    masks = []
    for access in dict.fromkeys(expression_accesses(statement.arg)):
        fill = ftypes[access.tns].fill_value
        if access.tns == statement.tns or is_dynamic(fill):
            continue
        fill = fill.value
        if _is_noop(assume_fill(statement.arg, access, fill), op):
            masks.append(Mask(access, fill, when_fill=False))
        elif _is_noop(assume_not_fill(statement.arg, access, fill), op):
            masks.append(Mask(access, fill, when_fill=True))
    return tuple(masks)
