"""Delta Stepping Pass

A fixpoint loop which DeltaSteppingAnalysisPass finds computes

    fixpoint(A)
        A_new[out] ⊕= T_B(A[idxs])
        A[out] ⊕= A_new[out]
    end

where ⊕ is intensive and T_B extensive, so an entry of A only moves down by
contributions of entries below it (or the reverse). The rewrite processes
the entries of A in buckets of width delta, walking from the start of A in
the direction of ⊕. A sparse frontier F, holding identity elsewhere, holds
the entries of the bucket, which are relaxed into a sparse R. The entries R
improves and keeps in the bucket are the next frontier, until there are
none, so each relaxation only visits the entries which changed:

    delta[] = mean(|B[bidxs]| where B[bidxs] != fill)
    start[] ⊕= A[out]
    bucket[] = 0
    remaining[] = 1
    while remaining[] > 0
        lo[] = start[] + bucket[] * delta[]
        hi[] = start[] + (bucket[] + 1) * delta[]
        F[out] = where(lo[] <= A[out] < hi[], A[out], identity)
        count[] += F[out] != identity
        while count[] > 0
            R[out] ⊕= T_B(F[idxs])
            F[out] = where(lo[] <= R[out] < hi[] and ⊕(R[out], A[out]) != A[out], R[out], identity)
            A[out] ⊕= R[out]
            count[] = 0
            count[] += F[out] != identity
        end
        bucket[] += 1
        remaining[] = 0
        remaining[] += (A[out] >= start[] + bucket[] * delta[]) and (A[out] != fill)
    end

As identity is the fill of F and R, a relaxation only does work for the
entries F stores and a fold for the entries R stores. F and R are
SparseByteMaps, which take writes in any order.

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
        while count[] > 0
            R[out] ⊕= T_B_L(F[idxs])
            ...
        end
        F[out] = where(lo[] <= A[out] < hi[], A[out], identity)
        R[out] ⊕= T_B_H(F[idxs])
        A[out] ⊕= R[out]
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
        identity = Literal(dtype(candidate.identity))
        frontier = self._sparse(f"{tns.name}_frontier", tns, "SparseByteMap", identity)
        reached = self._sparse(f"{tns.name}_reached", tns, "SparseByteMap", identity)

        statements = [
            *self._define_delta(delta, candidate.weights, dtype),
            Einsum(f, start.tns, (), Access(tns, out)),
            *self._allocate(frontier, tns),
            *self._allocate(reached, tns),
        ]
        if candidate.weight is None:
            statements.extend(
                self._buckets(candidate, delta, start, frontier, reached, None, None)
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
                    self._buckets(candidate, delta, start, frontier, reached, None, None),
                    [
                        *split,
                        *self._buckets(
                            candidate, delta, start, frontier, reached, light, heavy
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
        frontier: Alias,
        reached: Alias,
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
        count = self._scalar("count", int_format)
        bound = _call(step, start, _call(ffuncs.mul, bucket, delta))
        next_bound = _call(
            step, start, _call(ffuncs.mul, _call(ffuncs.add, bucket, Literal(1)), delta)
        )
        define_lo, lo = self._define("lo", bound)
        define_hi, hi = self._define("hi", next_bound)

        current, new = Access(tns, out), Access(reached, out)
        args = list(call.args)
        args[candidate.position] = Access(frontier, call.args[candidate.position].idxs)
        heavy_relax: list[Node] = []
        if heavy is not None:
            args[candidate.weight] = heavy
            heavy_relax = [
                self._frontier(frontier, out, current, lo, hi, near, far, identity),
                *self._relaxation(reduction, fold, reached, args),
            ]
        if light is not None:
            args[candidate.weight] = light
        relax_reduction, relax_fold = self._relaxation(reduction, fold, reached, args)
        # The entries which the relaxation improves and keeps in the bucket
        # are relaxed again, until there are none.
        improved = _call(ffuncs.ne, Call(f, (new, current)), current)
        count_frontier = [
            _overwrite(count.tns, (), Literal(np.int64(0))),
            Einsum(
                Literal(ffuncs.add),
                count.tns,
                (),
                _call(ffuncs.ne, Access(frontier, out), identity),
            ),
        ]
        relax = [
            relax_reduction,
            self._frontier(
                frontier, out, new, lo, hi, near, far, identity, improved
            ),
            relax_fold,
            *count_frontier,
        ]
        fill = Literal(fmt.fill_value.value)
        not_past = _call(near, current, bound)
        bucket_body = [
            define_lo,
            define_hi,
            self._frontier(frontier, out, current, lo, hi, near, far, identity),
            *count_frontier,
            *self._while(_call(ffuncs.gt, count, Literal(0)), relax),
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

    def _sparse(self, name: str, source: Alias, level: str, fill: Literal) -> Alias:
        """A fresh tensor of the shape of source, dense but for its innermost
        level, holding fill."""
        alias = Alias(gensym(name))
        ndim = self.formats[source].ndim
        self.formats[alias] = fiber_ftype(("Dense",) * (ndim - 1) + (level,), fill.val)
        return alias

    def _frontier(
        self,
        frontier: Alias,
        out: tuple,
        value: Access,
        lo: Expression,
        hi: Expression,
        near: Any,
        far: Any,
        identity: Literal,
        cond: Expression | None = None,
    ) -> Einsum:
        """frontier[out] = value where value is in the bucket and cond holds,
        and identity elsewhere."""
        kept = self._in_bucket(value, lo, hi, near, far)
        if cond is not None:
            kept = _call(ffuncs.logical_and, kept, cond)
        return _overwrite(frontier, out, _call(ffuncs.where, kept, value, identity))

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
    def _relaxation(
        reduction: Einsum, fold: Einsum, reached: Alias, args: list[Expression]
    ) -> list[Einsum]:
        """R[out] ⊕= T_B(args), then A[out] ⊕= R[out]."""
        call = replace(reduction.arg, args=tuple(args))
        return [
            replace(reduction, tns=reached, arg=call),
            replace(fold, arg=Access(reached, fold.idxs)),
        ]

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
