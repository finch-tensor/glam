"""Delta Stepping Pass

A loop which DeltaSteppingAnalysisPass finds relaxes A towards a fixpoint

    while cond
        A_new[out] f= g(A[idxs], ...)
        A[out] f= A_new[out]
    end

where f and g are monotonic set functions in opposite directions, so an
entry of A only moves by contributions of entries further along in the
direction of f. The rewrite processes the entries of A in buckets of width
delta, walking from the start of A in the direction of f, and relaxes each
bucket until none of its entries changes:

    start[] f= A[out]
    bucket[] = 0
    remaining[] = 1
    while remaining[] > 0
        A_mask[out] = in_bucket(A[out])
        while true
            A_new[out] f= g(where(A_mask[idxs], A[idxs], identity), ...)
            A_mask[out] = (f(A_new[out], A[out]) != A[out]) and in_bucket(A_new[out])
            A[out] f= A_new[out]
            bucket_size[] = 0
            bucket_size[] += A_mask[out]
            if bucket_size[] == 0
                break
            end
        end
        bucket[] += 1
        remaining[] = 0
        remaining[] += not_past(A[out]) and (A[out] != fill)
    end

Bucket k holds the entries in [start + k * delta, start + (k + 1) * delta)
when f is decreasing, and in (start - (k + 1) * delta, start - k * delta]
when f is increasing. A_mask only holds the entries the fold changes, as
the entries of the bucket would otherwise stay in it forever.

When g is only monotonic on operands which meet a condition, the rewrite
runs only if A and the loop invariant operands of g meet it, and the
original loop runs otherwise.

The pass runs after ScalarExprHoisting, so it hoists the conditions of the
loops and branches it adds itself.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from finch.algebra import ffuncs, np_dtype
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Body,
    Break,
    Call,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)
from ...ir.formats import fiber_ftype
from ...ir.semirings import DECREASING, INCREASING, NONNEGATIVE
from ..core_analyze.delta_stepping_analysis import (
    DeltaCandidate,
    DeltaSteppingAnalysisPass,
)
from ..passes import GlamPassContext, Pass
from ..utils import define_extent, expression_accesses, scalar_format
from .active_set import ACTIVE_SET_LEVELS

# The width of a bucket.
# TODO: choose delta from the program or its arguments.
DELTA = 2

# The direction of f -> the ops which step a bound towards later buckets,
# check that a value is not before a bound, and check that it is before one.
BUCKET_OPS = {
    DECREASING: (ffuncs.add, ffuncs.ge, ffuncs.lt),
    INCREASING: (ffuncs.sub, ffuncs.le, ffuncs.gt),
}


def _call(op: Any, *args: Expression) -> Call:
    return Call(Literal(op), args)


def _overwrite(tns: Alias, idxs: tuple, arg: Expression) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), tns, idxs, arg)


class DeltaSteppingPass(Pass[Function]):
    """Pass that rewrites fixpoint loops to process their entries in
    buckets."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.candidates = context.get_result(DeltaSteppingAnalysisPass)
        if not self.candidates:
            return program
        self.formats = context.formats
        program = replace(program, body=Body(self._rewrite(program.body.bodies)))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case While() | FixpointLoop() if id(statement) in self.candidates:
                    statements.extend(
                        self._delta_step(statement, self.candidates[id(statement)])
                    )
                case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                    statements.append(
                        replace(statement, bodies=self._rewrite(loop_bodies))
                    )
                case IfElse(_, if_bodies, else_bodies):
                    statements.append(
                        replace(
                            statement,
                            if_bodies=self._rewrite(if_bodies),
                            else_bodies=self._rewrite(else_bodies),
                        )
                    )
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _scalar(self, name: str, fmt: Any) -> Access:
        alias = Alias(gensym(name))
        self.formats[alias] = fmt
        return Access(alias, ())

    def _define(self, name: str, expression: Expression) -> tuple[Einsum, Access]:
        """Define a fresh scalar as expression."""
        scalar = self._scalar(name, scalar_format(expression, self.formats))
        return _overwrite(scalar.tns, (), expression), scalar

    def _while(self, cond: Expression, bodies: list[Node]) -> list[Node]:
        """A loop over bodies while cond holds, with cond hoisted."""
        definition, alias = self._define("condition", cond)
        return [definition, While(alias, (*bodies, _overwrite(alias.tns, (), cond)))]

    def _if(
        self, cond: Expression, if_bodies: list[Node], else_bodies: list[Node]
    ) -> list[Node]:
        """A branch on cond, with cond hoisted."""
        definition, alias = self._define("condition", cond)
        return [definition, IfElse(alias, tuple(if_bodies), tuple(else_bodies))]

    def _guard(self, candidate: DeltaCandidate) -> tuple[list[Node], Expression]:
        """The statements which check that A and the loop invariant operands
        of g meet the condition of g, and whether they all do."""
        compare = ffuncs.ge if candidate.condition == NONNEGATIVE else ffuncs.le
        tns = candidate.fold.tns
        operands = [
            Access(tns, candidate.fold.idxs),
            *(
                access
                for access in expression_accesses(candidate.reduction.arg)
                if access.tns != tns
            ),
        ]
        statements: list[Node] = []
        checks: list[Expression] = []
        for operand in operands:
            # A reduction declares its scalar with the identity of its op,
            # which must be the fill of the scalar.
            check = self._scalar("ok", fiber_ftype((), np.True_))
            statements.append(_overwrite(check.tns, (), Literal(True)))
            statements.append(
                Einsum(
                    Literal(ffuncs.logical_and),
                    check.tns,
                    (),
                    _call(compare, operand, Literal(0)),
                )
            )
            checks.append(check)
        if len(checks) == 1:
            return statements, checks[0]
        return statements, _call(ffuncs.logical_and, *checks)

    def _delta_step(
        self, loop: While | FixpointLoop, candidate: DeltaCandidate
    ) -> list[Node]:
        reduction, fold = candidate.reduction, candidate.fold
        tns, new, out = fold.tns, reduction.tns, fold.idxs
        f = reduction.op
        call = reduction.arg
        source = call.args[candidate.position]
        fmt = self.formats[tns]
        dtype = np_dtype(fmt.element_type).type
        step, near, far = BUCKET_OPS[candidate.direction]

        int_format = fiber_ftype((), np.int64(0))
        delta = self._scalar("delta", scalar_format(Access(tns, out), self.formats))
        start = self._scalar("start", fiber_ftype((), dtype(candidate.identity)))
        bucket = self._scalar("bucket", int_format)
        remaining = self._scalar("remaining", int_format)
        bucket_size = self._scalar("bucket_size", int_format)
        mask = Alias(gensym(f"{tns.name}_mask"))
        self.formats[mask] = fiber_ftype(ACTIVE_SET_LEVELS[fmt.ndim], False)

        bound = _call(step, start, _call(ffuncs.mul, bucket, delta))
        next_bound = _call(
            step, start, _call(ffuncs.mul, _call(ffuncs.add, bucket, Literal(1)), delta)
        )

        def_extents: list[Node] = []
        extents: list[Access] = []
        for k in range(fmt.ndim):
            definition, extent = define_extent(tns, k, self.formats)
            def_extents.append(definition)
            extents.append(extent)

        current, updated = Access(tns, out), Access(new, out)
        masked = _call(
            ffuncs.where,
            Access(mask, source.idxs),
            source,
            Literal(dtype(candidate.identity)),
        )
        args = list(call.args)
        args[candidate.position] = masked
        changed = _call(ffuncs.ne, Call(f, (updated, current)), current)
        exit_bucket = self._if(
            _call(ffuncs.eq, bucket_size, Literal(0)), [Break()], []
        )
        relax = [
            replace(reduction, arg=replace(call, args=tuple(args))),
            _overwrite(
                mask,
                out,
                _call(ffuncs.logical_and, changed, self._in_bucket(updated, bound, next_bound, near, far)),
            ),
            fold,
            _overwrite(bucket_size.tns, (), Literal(0)),
            Einsum(Literal(ffuncs.add), bucket_size.tns, (), Access(mask, out)),
            *exit_bucket,
        ]
        fill = Literal(fmt.fill_value.value)
        not_past = _call(near, current, bound)
        bucket_body = [
            _overwrite(mask, out, self._in_bucket(current, bound, next_bound, near, far)),
            *self._while(Literal(True), relax),
            Einsum(Literal(ffuncs.add), bucket.tns, (), Literal(1)),
            _overwrite(remaining.tns, (), Literal(0)),
            Einsum(
                Literal(ffuncs.add),
                remaining.tns,
                (),
                _call(ffuncs.logical_and, not_past, _call(ffuncs.ne, current, fill)),
            ),
        ]
        statements = [
            _overwrite(delta.tns, (), Literal(dtype(DELTA))),
            Einsum(f, start.tns, (), current),
            _overwrite(bucket.tns, (), Literal(np.int64(0))),
            _overwrite(remaining.tns, (), Literal(np.int64(1))),
            *def_extents,
            Allocation(mask, tuple(extents)),
            *self._while(_call(ffuncs.gt, remaining, Literal(0)), bucket_body),
        ]
        if candidate.condition is None:
            return statements
        guard, ok = self._guard(candidate)
        return [*guard, *self._if(ok, statements, [loop])]

    @staticmethod
    def _in_bucket(
        value: Expression,
        bound: Expression,
        next_bound: Expression,
        near: Any,
        far: Any,
    ) -> Call:
        """Whether value is in the bucket between bound and next_bound."""
        return _call(
            ffuncs.logical_and, _call(near, value, bound), _call(far, value, next_bound)
        )
