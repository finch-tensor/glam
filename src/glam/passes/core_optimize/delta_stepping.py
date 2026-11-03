"""Delta Stepping Pass

A fixpoint loop which DeltaSteppingAnalysisPass finds computes

    fixpoint(A)
        A_new[out] ⊕= T_B(A[idxs])
        A[out] ⊕= A_new[out]
    end

where ⊕ is intensive and T_B extensive, so an entry of A only moves down by
contributions of entries below it (or the reverse). The rewrite processes
the entries of A in buckets of width delta, walking from the start of A in
the direction of ⊕, and runs the loop to a fixpoint on a copy of A whose
entries outside the bucket are masked out into A_masked:

    delta[] = mean(|B[bidxs]| where B[bidxs] != fill)
    start[] ⊕= A[out]
    bucket[] = 0
    remaining[] = 1
    while remaining[] > 0
        lo[] = start[] + bucket[] * delta[]
        hi[] = start[] + (bucket[] + 1) * delta[]
        A_bucket[out] = A[out]
        fixpoint(A_bucket)
            A_masked[out] = where(lo[] <= A_bucket[out] < hi[], A_bucket[out], identity)
            A_new[out] ⊕= T_B(A_masked[idxs])
            A_bucket[out] ⊕= A_new[out]
        end
        A[out] ⊕= A_bucket[out]
        bucket[] += 1
        remaining[] = 0
        remaining[] += (A[out] >= start[] + bucket[] * delta[]) and (A[out] != fill)
    end

The mask is a tensor of its own, so T_B reads it through an access, which
ActiveSetPass can give an active set.

When T_B(x) = x ⊗ B for a semiring (⊕, ⊗) whose zero is the fill of B, the
rewrite splits B ahead of the loop into its heavy edges B_H, those meeting
the condition heavy which DeltaSteppingAnalysisPass derives with z3, and its
light edges B_L, the rest, with the fill of B elsewhere. The inner loop
relaxes only B_L, as a heavy edge moves an entry out of its bucket, and B_H
is relaxed once from the settled bucket after it. For x + B, heavy is
delta <= B:

    B_L[bidxs] = where(not heavy(B[bidxs], delta[]), B[bidxs], fill)
    B_H[bidxs] = where(heavy(B[bidxs], delta[]), B[bidxs], fill)
    ...
        fixpoint(A_bucket)
            A_masked[out] = where(lo[] <= A_bucket[out] < hi[], A_bucket[out], identity)
            A_new[out] ⊕= T_B_L(A_masked[idxs])
            A_bucket[out] ⊕= A_new[out]
        end
        A[out] ⊕= A_bucket[out]
        A_masked[out] = where(lo[] <= A[out] < hi[], A[out], identity)
        A_new[out] ⊕= T_B_H(A_masked[idxs])
        A[out] ⊕= A_new[out]
    ...

The split only pays off when B has heavy edges, so the rewrite first checks
at runtime whether every edge is light, the fill of B aside, and runs the
loop on B unsplit when it is:

    light[] = true
    light[] and= (B[bidxs] == fill) or not heavy(B[bidxs], delta[])
    if light[]
        the loop on B
    else
        the loop on B_L and B_H
    end

Bucket k holds the entries in [start + k * delta, start + (k + 1) * delta)
when ⊕ is intensive, and in (start - (k + 1) * delta, start - k * delta]
when ⊕ is extensive.

The user gives delta as the delta_stepping_delta metadata of the program.
Otherwise delta is the mean magnitude of the elements of B other than its
fill, or 1 when B has none, is all zero, or T_B reads several tensors.

When T_B only moves entries the other way under a precondition on B, the
rewrite runs only if every element of B meets it, and the original loop
runs otherwise.

The pass runs after ScalarExprHoisting, so it hoists the conditions of the
loops and branches it adds itself, and before LowerFixpointLoops, which
lowers the fixpoint loop it adds.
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
from ...ir.formats import fiber_ftype, with_fill
from ..core_analyze.delta_stepping_analysis import (
    DeltaCandidate,
    DeltaSteppingAnalysisPass,
)
from ..passes import GlamPassContext, Pass
from ..utils import define_extent, scalar_format

# The metadata key of the width of a bucket.
DELTA_STEPPING_DELTA = "delta_stepping_delta"

# Whether ⊕ is intensive -> the ops which step a bound towards later buckets,
# check that a value is not before a bound, and check that it is before one.
BUCKET_OPS = {
    True: (ffuncs.add, ffuncs.ge, ffuncs.lt),
    False: (ffuncs.sub, ffuncs.le, ffuncs.gt),
}


def _call(op: Any, *args: Expression) -> Call:
    return Call(Literal(op), args)


def _overwrite(tns: Alias, idxs: tuple, arg: Expression) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), tns, idxs, arg)


class DeltaSteppingPass(Pass[Function]):
    """Pass that rewrites stratifiable fixpoint loops to process their
    entries in buckets."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.candidates = context.get_result(DeltaSteppingAnalysisPass)
        if not self.candidates:
            return program
        self.formats = context.formats
        self.delta = context.metadata.get(DELTA_STEPPING_DELTA)
        program = replace(program, body=Body(self._rewrite(program.body.bodies)))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case FixpointLoop() if id(statement) in self.candidates:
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

    def _guard(self, precondition: Expression) -> tuple[list[Node], Access]:
        """The statements which check that every element of B meets
        precondition, and whether it does."""
        # A reduction declares its scalar with the identity of its op,
        # which must be the fill of the scalar.
        ok = self._scalar("ok", fiber_ftype((), np.True_))
        statements: list[Node] = [
            _overwrite(ok.tns, (), Literal(True)),
            Einsum(Literal(ffuncs.logical_and), ok.tns, (), precondition),
        ]
        return statements, ok

    def _delta_step(
        self, loop: FixpointLoop, candidate: DeltaCandidate
    ) -> list[Node]:
        reduction, fold = candidate.reduction, candidate.fold
        tns, out = fold.tns, fold.idxs
        f = reduction.op
        call = reduction.arg
        fmt = self.formats[tns]
        dtype = np_dtype(fmt.element_type).type

        # The analysis names delta in the condition the heavy edges meet.
        delta = Access(candidate.delta, ())
        self.formats[candidate.delta] = scalar_format(Access(tns, out), self.formats)
        start = self._scalar("start", fiber_ftype((), dtype(candidate.identity)))
        copy = Alias(gensym(f"{tns.name}_bucket"))
        self.formats[copy] = fmt
        masked = Alias(gensym(f"{tns.name}_masked"))
        self.formats[masked] = with_fill(fmt, dtype(candidate.identity))

        statements = [
            *self._define_delta(delta, candidate.weights, dtype),
            Einsum(f, start.tns, (), Access(tns, out)),
            *self._allocate(copy, tns),
            *self._allocate(masked, tns),
        ]
        if candidate.weight is None:
            statements.extend(
                self._buckets(candidate, delta, start, copy, masked, None, None)
            )
        else:
            weights = call.args[candidate.weight]
            split, light, heavy = self._split(weights, candidate.heavy)
            fill = Literal(self.formats[weights.tns].fill_value.value)
            # Every edge is light, so B needs no split.
            check, all_light = self._guard(
                _call(
                    ffuncs.logical_or,
                    _call(ffuncs.eq, weights, fill),
                    _call(ffuncs.logical_not, candidate.heavy),
                )
            )
            statements.extend(check)
            statements.extend(
                self._if(
                    all_light,
                    self._buckets(candidate, delta, start, copy, masked, None, None),
                    [
                        *split,
                        *self._buckets(
                            candidate, delta, start, copy, masked, light, heavy
                        ),
                    ],
                )
            )
        if candidate.precondition is None:
            return statements
        guard, ok = self._guard(candidate.precondition)
        return [*guard, *self._if(ok, statements, [loop])]

    def _buckets(
        self,
        candidate: DeltaCandidate,
        delta: Access,
        start: Access,
        copy: Alias,
        masked: Alias,
        light: Access | None,
        heavy: Access | None,
    ) -> list[Node]:
        """The loop over the buckets of A, which relaxes B, or light inside
        each bucket and heavy once it settles when B is split."""
        reduction, fold = candidate.reduction, candidate.fold
        tns, out = fold.tns, fold.idxs
        f = reduction.op
        call = reduction.arg
        fmt = self.formats[tns]
        dtype = np_dtype(fmt.element_type).type
        identity = Literal(dtype(candidate.identity))
        step, near, far = BUCKET_OPS[candidate.intensive]

        int_format = fiber_ftype((), np.int64(0))
        bucket = self._scalar("bucket", int_format)
        remaining = self._scalar("remaining", int_format)
        bound = _call(step, start, _call(ffuncs.mul, bucket, delta))
        next_bound = _call(
            step, start, _call(ffuncs.mul, _call(ffuncs.add, bucket, Literal(1)), delta)
        )
        define_lo, lo = self._define("lo", bound)
        define_hi, hi = self._define("hi", next_bound)

        current, copied = Access(tns, out), Access(copy, out)
        args = list(call.args)
        args[candidate.position] = Access(masked, call.args[candidate.position].idxs)
        heavy_relax: list[Node] = []
        if heavy is not None:
            args[candidate.weight] = heavy
            heavy_relax = [
                self._mask(masked, current, lo, hi, near, far, identity),
                replace(reduction, arg=replace(call, args=tuple(args))),
                replace(fold),
            ]
        if light is not None:
            args[candidate.weight] = light
        relax = FixpointLoop(
            (copy,),
            (
                self._mask(masked, copied, lo, hi, near, far, identity),
                replace(reduction, arg=replace(call, args=tuple(args))),
                replace(fold, tns=copy),
            ),
        )
        fill = Literal(fmt.fill_value.value)
        not_past = _call(near, current, bound)
        bucket_body = [
            define_lo,
            define_hi,
            _overwrite(copy, out, current),
            relax,
            Einsum(f, tns, out, copied),
            *heavy_relax,
            Einsum(Literal(ffuncs.add), bucket.tns, (), Literal(1)),
            _overwrite(remaining.tns, (), Literal(0)),
            Einsum(
                Literal(ffuncs.add),
                remaining.tns,
                (),
                _call(ffuncs.logical_and, not_past, _call(ffuncs.ne, current, fill)),
            ),
        ]
        return [
            _overwrite(bucket.tns, (), Literal(np.int64(0))),
            _overwrite(remaining.tns, (), Literal(np.int64(1))),
            *self._while(_call(ffuncs.gt, remaining, Literal(0)), bucket_body),
        ]

    def _mask(
        self,
        masked: Alias,
        value: Access,
        lo: Expression,
        hi: Expression,
        near: Any,
        far: Any,
        identity: Literal,
    ) -> Einsum:
        """masked[out] = value where value is in the bucket, and identity
        elsewhere."""
        kept = self._in_bucket(value, lo, hi, near, far)
        return _overwrite(masked, value.idxs, _call(ffuncs.where, kept, value, identity))

    def _define_delta(
        self, delta: Access, weights: Access | None, dtype: Any
    ) -> list[Node]:
        """The statements which define delta as the width the user gives, or
        else the mean magnitude of the elements of weights other than its
        fill."""
        if self.delta is not None:
            return [_overwrite(delta.tns, (), Literal(dtype(self.delta)))]
        if weights is None:
            return [_overwrite(delta.tns, (), Literal(dtype(1)))]
        fmt = self.formats[weights.tns]
        stored = _call(ffuncs.ne, weights, Literal(fmt.fill_value.value))
        magnitude = _call(
            ffuncs.where,
            stored,
            _call(ffuncs.abs, weights),
            Literal(np_dtype(fmt.element_type).type(0)),
        )
        total = self._scalar("total", scalar_format(magnitude, self.formats))
        count = self._scalar("count", fiber_ftype((), np.int64(0)))
        # A zero delta never moves past the first bucket, and a zero total
        # leaves no width to take the mean of.
        mean = _call(
            ffuncs.where,
            _call(ffuncs.gt, total, Literal(0)),
            _call(ffuncs.truediv, total, count),
            Literal(dtype(1)),
        )
        return [
            Einsum(Literal(ffuncs.add), total.tns, (), magnitude),
            Einsum(Literal(ffuncs.add), count.tns, (), stored),
            _overwrite(delta.tns, (), mean),
        ]

    def _allocate(self, tns: Alias, source: Alias) -> list[Node]:
        """The statements which allocate tns with the shape of source."""
        statements: list[Node] = []
        extents: list[Access] = []
        for k in range(self.formats[source].ndim):
            definition, extent = define_extent(source, k, self.formats)
            statements.append(definition)
            extents.append(extent)
        return [*statements, Allocation(tns, tuple(extents))]

    def _split(
        self, weights: Access, heavy: Expression
    ) -> tuple[list[Node], Access, Access]:
        """The statements which split weights into its light edges, which
        don't meet heavy, and its heavy edges, which do, and the two."""
        fmt = self.formats[weights.tns]
        fill = Literal(fmt.fill_value.value)
        statements: list[Node] = []
        accesses: list[Access] = []
        for suffix, cond in (("L", _call(ffuncs.logical_not, heavy)), ("H", heavy)):
            alias = Alias(gensym(f"{weights.tns.name}_{suffix}"))
            self.formats[alias] = fmt
            kept = _call(ffuncs.where, cond, weights, fill)
            statements.extend(self._allocate(alias, weights.tns))
            statements.append(_overwrite(alias, weights.idxs, kept))
            accesses.append(Access(alias, weights.idxs))
        light, heavy = accesses
        return statements, light, heavy

    @staticmethod
    def _in_bucket(
        value: Expression,
        lo: Expression,
        hi: Expression,
        near: Any,
        far: Any,
    ) -> Call:
        """Whether value is in the bucket between lo and hi."""
        return _call(ffuncs.logical_and, _call(near, value, lo), _call(far, value, hi))
