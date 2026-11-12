"""Delta Stepping Pass

For an idempotent op ⊕ and a translation T_B, such as T_B(x) = x ⊗ B or
B ⊗ x, a fixpoint loop holding nothing but

    fixpoint(A)
        A_new[out] ⊕= T_B(A[idxs])
        A[out] ⊕= A_new[out]
    end

computes the fixed-point idempotent semiring einsum A = A ⊕ ⊕(T_B(A)). It
can be stratified when ⊕ is intensive and T_B extensive, so an entry of A
only moves down by contributions of entries below it, or when ⊕ is
extensive and T_B intensive, the reverse. Every operand of T_B other than A
is loop invariant.

The rewrite processes the entries of A in buckets of width delta, walking
from the start of A in the direction of ⊕. A dense F, holding identity
elsewhere, holds the entries of the bucket, which are relaxed into a sparse
R until an iteration leaves A unchanged:

    delta[] = mean(|B[bidxs]| where B[bidxs] != fill)
    start[] ⊕= A[out]
    bucket[] = 0
    remaining[] = 1
    while remaining[] > 0
        lo[] = start[] + bucket[] * delta[]
        hi[] = start[] + (bucket[] + 1) * delta[]
        fixpoint(A)
            F[out] = where(lo[] <= A[out] < hi[], A[out], identity)
            R[out] ⊕= T_B(F[idxs])
            A[out] ⊕= R[out]
        end
        bucket[] += 1
        remaining[] = 0
        remaining[] += (A[out] >= start[] + bucket[] * delta[]) and (A[out] != fill)
    end

F is written before it is read, so A is the only input of the fixpoint
loop, and F holds the bucket of the final A once the loop stops. An empty
bucket stops after one iteration, which leaves A unchanged. As T_B moves
entries the other way, no entry leaves the bucket towards lo, so F only
changes where an entry enters the bucket or improves in it. The rewrite
relaxes all of F each time, and ActiveSetPass narrows the relaxation to the
entries of F which changed since the last iteration. F is dense, as it
is rebuilt from all of A each time. As identity is the fill of R, a fold
only does work for the entries R stores. R is a SparseByteMap, which takes
writes in any order.

When T_B(x) = x ⊗ B for a semiring (⊕, ⊗) whose zero is the fill of B, the
rewrite splits B ahead of the loop into its heavy edges B_H, those meeting
the condition heavy which z3 derives, and its
light edges B_L, the rest, with the fill of B elsewhere. The inner loop
relaxes only B_L, as a heavy edge moves an entry out of its bucket, and B_H
is relaxed once from the settled bucket F after it, into a sparse R_H of
its own. For x + B, heavy is delta <= B:

    B_L[bidxs] = where(not heavy(B[bidxs], delta[]), B[bidxs], fill)
    B_H[bidxs] = where(heavy(B[bidxs], delta[]), B[bidxs], fill)
    ...
        fixpoint(A)
            ...
            R[out] ⊕= T_B_L(F[idxs])
            ...
        end
        R_H[out] ⊕= T_B_H(F[idxs])
        A[out] ⊕= R_H[out]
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

The precondition is the weakest condition on B under which T_B is
extensive, x <= T_B(x) for every x, or intensive, T_B(x) <= x for every x.
Each access stands for one element, as the ops of T_B are element wise, so A
becomes the variable x and each other access a variable of its own.
Eliminating x with z3 leaves a condition on the variables of B, such as
0 <= G[i, j] for x + G[i, j]. Likewise heavy is found by eliminating x from
x + delta <= x ⊗ B. There are no heavy edges for some semirings, as with
min(x, B) under max, and then B is not split.

The pass runs after ScalarExprHoisting, so it hoists the conditions of the
loops and branches it adds itself.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any

import numpy as np
import z3
from finch.algebra import ffuncs, init_value, np_dtype
from finch.symbolic import gensym
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    PointwiseCall,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Node,
    While,
    FunctionCall,
    TENSOR,
)
from ...ir.formats import fiber_ftype
from ...ir.semirings import EXTENSIVE_OPS, IDEMPOTENT_OPS, INTENSIVE_OPS, SEMIRINGS
from ..core_normalize.infer_inplace_ops import infer_inplace_op
from ..passes import GlamPassContext, Pass
from ..utils import define_extent, expression_accesses, scalar_format

# The glam ops which to_z3 expresses.
TO_Z3_OPS = frozenset({ffuncs.add, ffuncs.sub, ffuncs.mul, ffuncs.min, ffuncs.max})

# How long eliminating x from a heavy claim may take.
QE_TIMEOUT_MS = 1000

# z3 op -> the glam op of the expression it becomes.
FROM_Z3 = {
    z3.Z3_OP_LE: ffuncs.le,
    z3.Z3_OP_GE: ffuncs.ge,
    z3.Z3_OP_LT: ffuncs.lt,
    z3.Z3_OP_GT: ffuncs.gt,
    z3.Z3_OP_EQ: ffuncs.eq,
    z3.Z3_OP_AND: ffuncs.logical_and,
    z3.Z3_OP_OR: ffuncs.logical_or,
    z3.Z3_OP_NOT: ffuncs.logical_not,
    z3.Z3_OP_ADD: ffuncs.add,
    z3.Z3_OP_SUB: ffuncs.sub,
    z3.Z3_OP_MUL: ffuncs.mul,
    z3.Z3_OP_UMINUS: ffuncs.neg,
}


def _z3_call(op: Any, terms: list[z3.ArithRef]) -> z3.ArithRef:
    """The z3 term of op, one of TO_Z3_OPS, applied to terms."""
    if op is ffuncs.add:
        return z3.Sum(*terms)
    if op is ffuncs.mul:
        return z3.Product(*terms)
    a, b = terms
    if op is ffuncs.sub:
        return a - b
    if op is ffuncs.min:
        return z3.If(a <= b, a, b)
    return z3.If(a >= b, a, b)


def to_z3(
    expression: Expression, tns: Alias, x: z3.ArithRef, variables: dict[Access, Any]
) -> z3.ArithRef | None:
    """expression as a z3 term, with accesses of tns as x and every other
    access as its variable in variables, or None if it has an op or literal
    z3 can't express."""
    match expression:
        case Access(alias, _) if alias == tns:
            return x
        case Access():
            if expression not in variables:
                variables[expression] = z3.Real(f"v{len(variables)}")
            return variables[expression]
        case Literal(val) if isinstance(val, Real) and math.isfinite(val):
            return z3.RealVal(float(val))
        case PointwiseCall(Literal(op), args) if op in TO_Z3_OPS:
            terms = [to_z3(arg, tns, x, variables) for arg in args]
            if any(term is None for term in terms):
                return None
            return _z3_call(op, terms)
        case _:
            return None


def from_z3(term: z3.ExprRef, accesses: dict[str, Access]) -> Expression | None:
    """term as a glam expression, with the variables named in accesses as
    their accesses, or None if it has a z3 op glam can't express."""
    if z3.is_rational_value(term):
        value = term.as_fraction()
        if value.denominator == 1:
            return Literal(int(value.numerator))
        return Literal(float(value))
    if z3.is_const(term) and str(term) in accesses:
        return accesses[str(term)]
    kind = term.decl().kind()
    if kind not in FROM_Z3:
        return None
    args = [from_z3(child, accesses) for child in term.children()]
    if any(arg is None for arg in args):
        return None
    return PointwiseCall(Literal(FROM_Z3[kind]), tuple(args))


def translation_precondition(
    translation: Expression, tns: Alias, extensive: bool
) -> tuple[bool, Expression | None]:
    """Whether translation, a function of tns and loop invariant operands B,
    is extensive (or intensive) under some condition on B alone, and that
    condition, which is None when it always holds."""
    x = z3.Real("x")
    variables: dict[Access, Any] = {}
    term = to_z3(translation, tns, x, variables)
    if term is None:
        return False, None
    claim = x <= term if extensive else term <= x
    condition = z3.Then("qe2", "simplify")(z3.ForAll([x], claim)).as_expr()
    if z3.is_true(condition):
        return True, None
    if z3.is_false(condition):
        return False, None
    precondition = from_z3(condition, _accesses(variables))
    return precondition is not None, precondition



def _accesses(variables: dict[Access, Any]) -> dict[str, Access]:
    """The access of each z3 variable in variables, by its name."""
    return {str(variable): access for access, variable in variables.items()}


def heavy_condition(
    translation: Expression, tns: Alias, delta: Access, extensive: bool
) -> Expression | None:
    """The condition on B and delta under which translation moves every
    entry of tns by at least delta, up if extensive and down otherwise, so
    an edge which meets it always leaves its bucket, or None if no edge can
    for a positive delta."""
    x = z3.Real("x")
    variables: dict[Access, Any] = {delta: z3.Real("delta")}
    term = to_z3(translation, tns, x, variables)
    if term is None:
        return None
    width = variables[delta]
    claim = x + width <= term if extensive else term <= x - width
    # Eliminating x from a non-linear claim with delta as a parameter may
    # not terminate.
    eliminate = z3.TryFor(z3.Then("qe2", "simplify"), QE_TIMEOUT_MS)
    try:
        condition = eliminate(z3.ForAll([x], claim)).as_expr()
    except z3.Z3Exception:
        return None
    solver = z3.Solver()
    solver.add(condition, width > 0)
    if solver.check() != z3.sat:
        return None
    if z3.is_true(condition):
        return Literal(True)
    return from_z3(condition, _accesses(variables))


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


def _heavy_split(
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
    weight, heavy = _heavy_split(call, tns, positions[0], f.val, intensive, delta, formats)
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


def _find_candidates(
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
                _find_candidates(loop_bodies, formats, candidates)
            case While(_, loop_bodies):
                _find_candidates(loop_bodies, formats, candidates)
            case IfElse(_, if_bodies, else_bodies):
                _find_candidates(if_bodies, formats, candidates)
                _find_candidates(else_bodies, formats, candidates)


def find_candidates(
    program: Function, formats: Mapping[Alias, FiberTensorFType]
) -> DeltaCandidates:
    """The fixpoint loops of program which can be stratified, by their id."""
    candidates: DeltaCandidates = {}
    _find_candidates(program.body.bodies, formats, candidates)
    return candidates


# The metadata key of the width of a bucket.
DELTA_STEPPING_DELTA = "delta_stepping_delta"

# Whether ⊕ is intensive -> the ops which step a bound towards later buckets,
# check that a value is not before a bound, and check that it is before one.
BUCKET_OPS = {
    True: (ffuncs.add, ffuncs.ge, ffuncs.lt),
    False: (ffuncs.sub, ffuncs.le, ffuncs.gt),
}


def _call(op: Any, *args: Expression) -> PointwiseCall:
    return PointwiseCall(Literal(op), args)


def _overwrite(tns: Alias, idxs: tuple, arg: Expression) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), tns, idxs, arg)


class DeltaSteppingPass(Pass[Function]):
    """Pass that rewrites stratifiable fixpoint loops to process their
    entries in buckets."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.candidates = find_candidates(program, context.formats)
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
        bucket = self._tensor(f"{tns.name}_bucket", tns, "Dense", identity)

        statements = [
            *self._define_delta(delta, candidate.weights, dtype),
            Einsum(f, start.tns, (), Access(tns, out)),
            *self._allocate(bucket, tns),
        ]
        if candidate.weight is None:
            statements.extend(
                self._buckets(candidate, delta, start, bucket, None, None)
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
                    self._buckets(candidate, delta, start, bucket, None, None),
                    [
                        *split,
                        *self._buckets(candidate, delta, start, bucket, light, heavy),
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
        bucket_mask: Alias,
        light: Access | None,
        heavy: Access | None,
    ) -> list[Node]:
        """The loop over the buckets of A, which relaxes B, or light inside
        each bucket and heavy once it settles when B is split."""
        reduction, fold = candidate.reduction, candidate.fold
        tns, out = fold.tns, fold.idxs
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

        current = Access(tns, out)
        args = list(call.args)
        args[candidate.position] = Access(
            bucket_mask, call.args[candidate.position].idxs
        )
        # Each relaxation reduces into a tensor of its own, so that its fold
        # is the only statement which reads it.
        reached = self._tensor(f"{tns.name}_reached", tns, "SparseByteMap", identity)
        allocations = self._allocate(reached, tns)
        heavy_relax: list[Node] = []
        if heavy is not None:
            reached_heavy = self._tensor(
                f"{tns.name}_reached_heavy", tns, "SparseByteMap", identity
            )
            allocations.extend(self._allocate(reached_heavy, tns))
            args[candidate.weight] = heavy
            # The fixpoint loop leaves the settled bucket in the mask.
            heavy_relax = self._relaxation(reduction, fold, reached_heavy, args)
        if light is not None:
            args[candidate.weight] = light
        # The bucket is relaxed again until an iteration leaves A unchanged.
        relax = FixpointLoop(
            (tns,),
            (
                self._bucket_mask(bucket_mask, out, current, lo, hi, near, far, identity),
                *self._relaxation(reduction, fold, reached, args),
            ),
        )
        fill = Literal(fmt.fill_value.value)
        not_past = _call(near, current, bound)
        bucket_body = [
            define_lo,
            define_hi,
            relax,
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
            *allocations,
            _overwrite(bucket.tns, (), Literal(np.int64(0))),
            _overwrite(remaining.tns, (), Literal(np.int64(1))),
            *self._while(_call(ffuncs.gt, remaining, Literal(0)), bucket_body),
        ]

    def _tensor(self, name: str, source: Alias, level: str, fill: Literal) -> Alias:
        """A fresh tensor of the shape of source, dense but for its innermost
        level, holding fill."""
        alias = Alias(gensym(name))
        ndim = self.formats[source].ndim
        self.formats[alias] = fiber_ftype(("Dense",) * (ndim - 1) + (level,), fill.val)
        return alias

    def _bucket_mask(
        self,
        mask: Alias,
        out: tuple,
        value: Access,
        lo: Expression,
        hi: Expression,
        near: Any,
        far: Any,
        identity: Literal,
    ) -> Einsum:
        """mask[out] = value where value is in the bucket, and identity
        elsewhere."""
        kept = self._in_bucket(value, lo, hi, near, far)
        return _overwrite(mask, out, _call(ffuncs.where, kept, value, identity))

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
        return [*statements, FunctionCall(tns, Literal(TENSOR), tuple(extents))]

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
    ) -> PointwiseCall:
        """Whether value is in the bucket between lo and hi."""
        return _call(ffuncs.logical_and, _call(near, value, lo), _call(far, value, hi))
