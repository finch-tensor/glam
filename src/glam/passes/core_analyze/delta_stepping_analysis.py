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

When T_B(x) = x ⊗ B for a semiring (⊕, ⊗) whose zero is the fill of B, the
rewrite splits B into light and heavy edges, as filling a dropped edge with
the zero makes it contribute nothing. The heavy edges are those which z3
proves move every entry by at least delta, and so out of its bucket, such as
delta <= B for x + B, found by eliminating x from x + delta <= x ⊗ B. There
are none for some semirings, as with min(x, B) under max, and then B is not
split.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from finch.algebra import init_value
from finch.symbolic import gensym
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    PointwiseCall,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Node,
    While,
)
from ...ir.semirings import EXTENSIVE_OPS, IDEMPOTENT_OPS, INTENSIVE_OPS, SEMIRINGS
from ..core_normalize.infer_inplace_ops import infer_inplace_op
from ..passes import GlamPassContext, Pass
from ..utils import expression_accesses
from .translation_precondition import heavy_condition, translation_precondition


@dataclass
class DeltaCandidate:
    """A fixpoint loop which DeltaSteppingPass rewrites."""

    # A_new[out] ⊕= T_B(A[idxs])
    reduction: Einsum
    # A[out] ⊕= A_new[out]
    fold: Einsum
    # The position of A among the arguments of T_B.
    position: int
    # Whether ⊕ is intensive, moving the entries of A down, rather than
    # extensive.
    intensive: bool
    # The condition B must meet for T_B to move entries the other way, or
    # None if it always does.
    precondition: Expression | None
    # The identity of ⊕, which masked out entries of A contribute.
    identity: Any
    # B when T_B reads a single tensor other than A, whose mean weight the
    # rewrite takes as delta unless the user gives one, or None.
    weights: Access | None
    # The delta the rewrite defines, which heavy names.
    delta: Alias
    # The position of B among the arguments of T_B when the rewrite splits it
    # into light and heavy edges, and the condition on B and delta which the
    # heavy ones meet, or None.
    weight: int | None
    heavy: Expression | None


# The candidates, by the id of their FixpointLoop.
DeltaCandidates = dict[int, DeltaCandidate]


def _split(
    call: PointwiseCall,
    tns: Alias,
    position: int,
    f: Any,
    intensive: bool,
    delta: Alias,
    formats: Mapping[Alias, FiberTensorFType],
) -> tuple[int | None, Expression | None]:
    """The position of B and the condition its heavy edges meet when call
    is x ⊗ B or B ⊗ x with x at position, B an access, and (f, ⊗) a semiring
    whose zero is the fill of B, or None and None."""
    if len(call.args) != 2 or (f, call.op.val) not in SEMIRINGS:
        return None, None
    weight = 1 - position
    weights = call.args[weight]
    if not isinstance(weights, Access) or len(set(weights.idxs)) != len(weights.idxs):
        return None, None
    zero, _ = SEMIRINGS[(f, call.op.val)]
    if formats[weights.tns].fill_value.value != zero:
        return None, None
    heavy = heavy_condition(call, tns, Access(delta, ()), extensive=intensive)
    if heavy is None:
        return None, None
    return weight, heavy


def _match_loop(
    loop: FixpointLoop, formats: Mapping[Alias, FiberTensorFType]
) -> DeltaCandidate | None:
    """The candidate loop is, or None."""
    # The loop holds the einsum and nothing else, as stratifying it would
    # change what any other statement sees during the loop.
    match loop.bodies:
        case (
            Einsum(arg=PointwiseCall() as call) as reduction,
            Einsum() as written_fold,
        ) if not (reduction.is_store or written_fold.is_store):
            pass
        case _:
            return None
    # A[out] = ⊕(A_new[out], A[out]) is the fold A[out] ⊕= A_new[out].
    fold = infer_inplace_op(written_fold)
    tns, new, f = fold.tns, reduction.tns, reduction.op
    # The statements compute A = A ⊕ ⊕(T_B(A)): the reduction overwrites the
    # tensor A_new with ⊕(T_B(A)), the fold folds exactly A_new into A with
    # the same ⊕, the loop is a fixpoint of A, and T_B is a function of a
    # single entry of A.
    if (
        not reduction.idxs
        or reduction.is_inplace
        or tns not in loop.tnss
        or fold.op != f
        or fold.arg != Access(new, fold.idxs)
        or [access.tns for access in expression_accesses(call)].count(tns) != 1
    ):
        return None
    # A is an argument of T_B itself, as in A ⊗ B or B ⊗ A, which the rewrite
    # masks to the entries of a bucket.
    positions = [
        position
        for position, arg in enumerate(call.args)
        if isinstance(arg, Access) and arg.tns == tns
    ]
    if not positions:
        return None
    # The loop only writes A and A_new, so B is loop invariant unless T_B
    # reads A_new.
    if new in {access.tns for access in expression_accesses(call)}:
        return None

    # ⊕ is idempotent and either intensive, moving entries down, or
    # extensive, moving them up.
    if f.val not in IDEMPOTENT_OPS or f.val not in INTENSIVE_OPS | EXTENSIVE_OPS:
        return None
    intensive = f.val in INTENSIVE_OPS
    # T_B moves entries the other way, x <= T_B(x) for an intensive ⊕ and
    # T_B(x) <= x for an extensive one, always or under a precondition on B
    # alone, which the rewrite checks at runtime.
    holds, precondition = translation_precondition(call, tns, extensive=intensive)
    if not holds:
        return None
    # The buckets step through the values of A by delta, so A is numeric.
    if np.asarray(formats[tns].fill_value.value).dtype == np.bool_:
        return None

    identity = init_value(f.val.ftype, formats[tns].element_type)
    others = {access for access in expression_accesses(call) if access.tns != tns}
    weights = next(iter(others)) if len(others) == 1 else None
    delta = Alias(gensym("delta"))
    weight, heavy = _split(call, tns, positions[0], f.val, intensive, delta, formats)
    return DeltaCandidate(
        reduction,
        fold,
        positions[0],
        intensive,
        precondition,
        identity,
        weights,
        delta,
        weight,
        heavy,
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
