"""Fixpoint loops which can be stratified, which DeltaSteppingPass rewrites
to process their entries in buckets.

For an idempotent op ⊕ and a translation T_B, such as T_B(x) = x ⊗ B or
B ⊗ x, a fixed-point idempotent semiring einsum is

    A = A ⊕ ⊕(T_B(A))

which a fixpoint loop holding nothing but

    fixpoint(A)
        A_new[out] ⊕= T_B(A[idxs])
        A[out] ⊕= A_new[out]
    end

computes. Such a loop can be stratified when ⊕ is intensive and T_B
extensive, so that an entry of A only moves down by contributions of
entries below it, or when ⊕ is extensive and T_B intensive, the reverse.
Every operand of T_B other than A is loop invariant.

T_B may only be extensive (or intensive) under a condition on B, such as
B >= 0 for x + B, which the rewrite checks at runtime.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from finch.algebra import init_value
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Node,
    While,
)
from ...ir.semirings import (
    DECREASING,
    EXTENSIVE_OPS,
    IDEMPOTENT_OPS,
    INCREASING,
    INTENSIVE_OPS,
)
from ..core_normalize.infer_inplace_ops import infer_inplace_op
from ..passes import GlamPassContext, Pass
from ..utils import expression_accesses
from .translation_precondition import translation_precondition


@dataclass
class DeltaCandidate:
    """A fixpoint loop which DeltaSteppingPass rewrites."""

    # A_new[out] ⊕= T_B(A[idxs])
    reduction: Einsum
    # A[out] ⊕= A_new[out]
    fold: Einsum
    # The position of A among the arguments of T_B.
    position: int
    # The direction in which ⊕ moves the entries of A.
    direction: str
    # The condition B must meet for T_B to move entries the other way, or
    # None if it always does.
    precondition: Expression | None
    # The identity of ⊕, which masked out entries of A contribute.
    identity: Any


# The candidates, by the id of their FixpointLoop.
DeltaCandidates = dict[int, DeltaCandidate]


def _match_loop(
    loop: FixpointLoop, formats: Mapping[Alias, FiberTensorFType]
) -> DeltaCandidate | None:
    """The candidate loop is, or None."""
    match loop.bodies:
        case (Einsum(arg=Call() as call) as reduction, Einsum() as written_fold):
            pass
        case _:
            return None
    # A[out] = ⊕(A_new[out], A[out]) is the fold A[out] ⊕= A_new[out].
    fold = infer_inplace_op(written_fold)
    tns, new, f = fold.tns, reduction.tns, reduction.op
    if (
        not reduction.idxs
        or reduction.is_inplace
        or tns not in loop.tnss
        or fold.op != f
        or fold.arg != Access(new, fold.idxs)
        or [access.tns for access in expression_accesses(call)].count(tns) != 1
    ):
        return None
    positions = [
        position
        for position, arg in enumerate(call.args)
        if isinstance(arg, Access) and arg.tns == tns
    ]
    if not positions:
        return None
    if new in {access.tns for access in expression_accesses(call)}:
        return None

    if f.val not in IDEMPOTENT_OPS:
        return None
    if f.val in INTENSIVE_OPS:
        direction = DECREASING
    elif f.val in EXTENSIVE_OPS:
        direction = INCREASING
    else:
        return None
    holds, precondition = translation_precondition(
        call, tns, extensive=direction == DECREASING
    )
    if not holds:
        return None
    if np.asarray(formats[tns].fill_value.value).dtype == np.bool_:
        return None

    identity = init_value(f.val.ftype, formats[tns].element_type)
    return DeltaCandidate(
        reduction, fold, positions[0], direction, precondition, identity
    )


def _analyze(
    bodies: tuple[Node, ...],
    formats: Mapping[Alias, FiberTensorFType],
    candidates: DeltaCandidates,
) -> None:
    for statement in bodies:
        match statement:
            case FixpointLoop(_, loop_bodies):
                candidate = _match_loop(statement, formats)
                if candidate is not None:
                    candidates[id(statement)] = candidate
                _analyze(loop_bodies, formats, candidates)
            case While(_, loop_bodies):
                _analyze(loop_bodies, formats, candidates)
            case IfElse(_, if_bodies, else_bodies):
                _analyze(if_bodies, formats, candidates)
                _analyze(else_bodies, formats, candidates)


class DeltaSteppingAnalysisPass(Pass[Function]):
    """Pass that records the fixpoint loops which DeltaSteppingPass
    rewrites."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        candidates: DeltaCandidates = {}
        _analyze(program.body.bodies, context.formats, candidates)
        context.set_result(self, candidates)
        return program
