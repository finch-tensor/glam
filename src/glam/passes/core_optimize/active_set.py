"""Active Set Optimization Pass

A statement A[out] f= g(args...) inside a loop, where f and g form a semiring
<f, g, val1, val2>, performs redundant work across iterations by recomputing
results assocaited with unchanged input entries. The active set optimization
introduces a rewrite that first computes an active mask for output entries that
need to be updated using input masks for loop-dependent inputs.

As a preparatory step we perform loop peeling. We choose to introduce a while
loop instead of an if since breaks may exist within the loop body and their
behavior within an if is undefined in the GLAM language.

                                            while cond                            
        while cond                              block (B1)                              
            block                               while cond            
        end                instead of             block (B2)
                                                end
                                                break
                                            end

A fixpoint loop is peeled the same way, into a fixpoint loop over B1, the
fixpoint loop over B2 and a break.

In block B1 every loop-dependent argument X[idxs] is copied into
X_prev[idxs] = X[idxs] right before the active set eligible statement and
its active set is created. The active sets are created in B1 rather than in
B2, since their extents must be scalars for them to live across iterations.

Then in block B2 we actually introduce active sets. Each X has a boolean
active set, which marks the entries of X which changed:
    active[idxs] = X_prev[idxs] != X[idxs]
    X_prev[idxs] = where(active[idxs], X[idxs], X_prev[idxs])

An active set takes byte map levels, which only store the entries which
changed. An active vector or matrix is dense instead, with the byte map
levels as its alternate format, and FormatSwapping keeps it in whichever
suits its density.

The active_set_equality_mode metadata picks when an entry changed. With
strict, the default, it is any change as above. With l1_norm_threshold and
the active_set_equality_threshold metadata t, it moved by more than t,
abs(X_prev[idxs] - X[idxs]) > t, and with relative_threshold it moved by
more than t relative to its previous value,
abs(X_prev[idxs] - X[idxs]) > t * abs(X_prev[idxs]). X_prev only takes the
entries which changed, so smaller moves add up until they exceed t.

The copy is a masked write, so it only visits the entries active stores.
After it X_prev holds X, which its PREVIOUS_VALUE metadata records, so
DuplicateCopiesAnalysisPass can drop the copy of X a lowered fixpoint loop
makes for the same iteration.

The update then runs on the outputs the active sets reach, which a boolean
active set, the active result, marks. Every loop-invariant argument L is a tensor
whose fill annihilates g, else the statement is left as is, so an output is
reached when any X changes at an entry it reduces over where every L stores
an entry, which a mask L_nonfill[idxs] = L[idxs] != val1 marks:
    active_result[out] or= (active_X or active_Y ...) and L_nonfill ...
    A_new[out] f= g(where(active_result[out], val2, val1), args...)
    A_merged[out] = where(active_result[out], A_new[out], A[out])
after which A[out] = A_merged[out]. LoopInvariantCodeMotion moves the masks
out of the loop.

The merge takes the result of the last iteration from A, unless another
statement of the loop writes A. The result is then kept in A_last, which B1
copies from A after the statement, and the merge reads instead:
    A_merged[out] = where(active_result[out], A_new[out], A_last[out])
    A_last[out] = A_merged[out]

When the statement has a single loop-dependent argument X and
IdentifyMonotonicSemiringEinsumExpr finds that its result is only folded
into an accumulator, as in fixpoint computations, the accumulator already
holds the contributions of the unchanged entries of X. The active set then
holds the changed entries of X themselves, and val1 elsewhere, and the
update skips the active result and reads it in place of X:
    active[idxs] = where(X_prev[idxs] != X[idxs], X[idxs], val1)
    X_prev[idxs] = where(active[idxs] != val1, X[idxs], X_prev[idxs])
    A[out] f= g(active[idxs], other args...)

A copy Y[idxs] = X[idxs] earlier in the loop body which
ReusableCopiesAnalysisPass finds reusable by the statement is dropped, and
Y is X_prev. Everywhere after the copy, Y then still holds the value X had
when the statement started.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the allocations in B2 out 
of the loop.

A statement is left unmasked when a loop nested before it in its loop body
gives one of its loop-dependent arguments an active set, as in the buckets
of delta-stepping:

    while remaining[] > 0
        fixpoint(A)
            F[out] = where(lo[] <= A[out] < hi[], A[out], identity)
            R[out] ⊕= T(F[idxs])                 (active set of F)
            A[out] ⊕= R[out]
        end
        R_H[out] ⊕= T_H(F[idxs])                 (left unmasked)
        ...
    end

The nested loop already runs X to a fixpoint of its own each iteration of
the outer loop, so X moves a lot between two iterations of the outer loop
(each bucket of F is disjoint from the last), and an active set of X there
costs comparisons of all of X with its previous value while leaving out
next to nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Break,
    Call,
    Einsum,
    FixpointLoop,
    Function,
    Expression,
    IfElse,
    Allocation,
    Literal,
    Node,
    While,
)
from ...ir.formats import byte_map_levels, fiber_ftype, with_fill
from ...ir.semirings import SEMIRINGS
from ..core_analyze.duplicate_copies import PREVIOUS_VALUE
from ..core_analyze.format_swapping_analysis import SWAPPED_NDIMS
from ..core_analyze.identify_monotonic_semiring_einsum_expr import (
    IdentifyMonotonicSemiringEinsumExpr,
)
from ..core_analyze.identify_monotonic_semiring_einsum_expr import (
    _is_fold_of as _is_fold_of_into,
)
from ..core_analyze.liveness_analysis import get_definitions_in_stmt
from ..core_analyze.loop_dependence_analysis import (
    LoopDependenceAnalysisPass,
    LoopDependenceInfo,
)
from ..passes import Pass, GlamPassContext
from ..core_analyze.reusable_copies import ReusableCopies, ReusableCopiesAnalysisPass
from ..utils import (
    clone,
    create_like,
    define_extent,
    expression_accesses,
    nested_statements,
)

# The metadata key of how an entry of a loop-dependent argument is compared
# with its previous value, strict by default.
ACTIVE_SET_EQUALITY_MODE = "active_set_equality_mode"
# The metadata key of the amount by which an entry must move to be active,
# which the threshold modes take.
ACTIVE_SET_EQUALITY_THRESHOLD = "active_set_equality_threshold"

STRICT = "strict"
L1_NORM_THRESHOLD = "l1_norm_threshold"
RELATIVE_THRESHOLD = "relative_threshold"
ACTIVE_SET_EQUALITY_MODES = (STRICT, L1_NORM_THRESHOLD, RELATIVE_THRESHOLD)


@dataclass
class LoopDependentArg:
    """An argument of a marked statement that is defined in its loop."""

    position: int
    access: Access
    prev: Alias
    active: Alias
    # The copy of the loop body whose alias prev is, which the rewrite drops.
    reused: Einsum | None


@dataclass
class MarkedStatement:
    """A semiring Einsum that the pass masks with active sets."""

    val1: Any
    val2: Any
    dependent_args: list[LoopDependentArg]
    # Whether the result of the statement is only folded into an
    # accumulator, so the update reads only the changed entries of its
    # single argument.
    fixpoint_fold: bool
    # The alias keeping the result of the statement, when another statement
    # of its loop writes its tensor.
    last: Alias | None


def _prev(arg: Access, reused: Einsum | None) -> Alias:
    """The alias of the copy reused, or a fresh one when there is none."""
    if reused is None:
        return Alias(gensym(f"{arg.tns.name}_prev"))
    return reused.tns


def _call(op: Any, *args: Expression) -> Call:
    return Call(Literal(op), args)


def _chain(op: Any, args: list[Expression]) -> Expression:
    """The binary op applied left to right over args."""
    result = args[0]
    for arg in args[1:]:
        result = _call(op, result, arg)
    return result


def _writes_elsewhere(statement: Einsum, bodies: tuple[Node, ...]) -> bool:
    """Whether a statement of bodies other than statement writes its tensor."""
    return any(
        isinstance(other, (Einsum, Allocation))
        and other is not statement
        and other.tns == statement.tns
        for other in nested_statements(bodies)
    )


def _restricts(arg: Expression, val1: Any, formats: Mapping[Alias, Any]) -> bool:
    """Whether arg is a tensor access whose fill annihilates g, so the
    entries it does not store contribute nothing."""
    if not isinstance(arg, Access):
        return False
    fmt = formats[arg.tns]
    return (
        fmt.ndim > 0
        and len(set(arg.idxs)) == len(arg.idxs)
        and fmt.fill_value.value == val1
    )


class ActiveSetPass(Pass[Function]):
    """Pass that masks semiring Einsums in loops with active sets."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        self.reusable = context.get_result(ReusableCopiesAnalysisPass)
        self.fixpoint = context.get_result(IdentifyMonotonicSemiringEinsumExpr)
        self.formats = context.formats
        self.mode = context.metadata.get(ACTIVE_SET_EQUALITY_MODE, STRICT)
        self.threshold = context.metadata.get(ACTIVE_SET_EQUALITY_THRESHOLD)
        self.alternate_formats = context.alternate_formats
        self.recomputed = context.recomputed
        self.marked: dict[int, MarkedStatement] = {}
        self._mark_active_set_eligible_stmt(program.body.bodies, in_loop=False)
        if not self.marked:
            return program
        self.dropped = {
            id(arg.reused)
            for marked in self.marked.values()
            for arg in marked.dependent_args
            if arg.reused is not None
        }
        program = replace(program, body=Body(self._rewrite(program.body.bodies)))
        context.rebuild_cfg(program)
        return program

    def _mark_active_set_eligible_stmt(
        self, bodies: tuple[Node, ...], in_loop: bool
    ) -> None:
        # The tensors given an active set in a loop nested earlier in bodies.
        nested_active: set[Alias] = set()
        for statement in bodies:
            match statement:
                # We only mark statements immediately within a loop
                # as active-set eligible, this is because statements
                # immediately within an if-else can generate compilcated
                # cases for peeling that we avoid altogether here.
                case Einsum() if in_loop:
                    marked = self._mark(
                        statement,
                        self.loop_dependence,
                        self.reusable.get(id(statement), {}),
                        id(statement) in self.fixpoint,
                        self.formats,
                        _writes_elsewhere(statement, bodies),
                    )
                    if marked is not None and not any(
                        arg.access.tns in nested_active
                        for arg in marked.dependent_args
                    ):
                        self.marked[id(statement)] = marked
                case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                    self._mark_active_set_eligible_stmt(loop_bodies, in_loop=True)
                    if in_loop:
                        nested_active |= self._active_tensors(loop_bodies)
                case IfElse(_, if_bodies, else_bodies):
                    self._mark_active_set_eligible_stmt(if_bodies, in_loop=False)
                    self._mark_active_set_eligible_stmt(else_bodies, in_loop=False)

    def _active_tensors(self, bodies: tuple[Node, ...]) -> set[Alias]:
        """The loop-dependent arguments given an active set by the statements
        marked in bodies, nested ones included."""
        return {
            arg.access.tns
            for statement in nested_statements(bodies)
            if id(statement) in self.marked
            for arg in self.marked[id(statement)].dependent_args
        }

    @staticmethod
    def _mark(
        statement: Einsum,
        loop_dependence: LoopDependenceInfo,
        reusable: dict[Alias, Einsum],
        fixpoint: bool,
        formats: Mapping[Alias, Any],
        rewritten: bool,
    ) -> MarkedStatement | None:
        """Return how to mask statement, or None if it is left unchanged.
        reusable holds the copies statement may reuse, by the alias each
        copies, fixpoint whether its result is only folded into an
        accumulator, and rewritten whether its loop writes its tensor
        elsewhere. Outside the fast path, every loop-invariant argument must
        be a tensor whose fill annihilates g."""
        if statement.is_inplace or not isinstance(statement.arg, Call):
            return None
        semiring = SEMIRINGS.get((statement.op.val, statement.arg.op.val))
        if semiring is None:
            return None

        loop_dependent = loop_dependence.get_loop_dependent_args(statement)
        dependent_args = [
            LoopDependentArg(
                position,
                arg,
                _prev(arg, reusable.get(arg.tns)),
                Alias(gensym("active")),
                reusable.get(arg.tns),
            )
            for position, arg in enumerate(statement.arg.args)
            if isinstance(arg, Access) and arg.tns in loop_dependent
        ]
        if not dependent_args:
            return None
        fixpoint_fold = len(dependent_args) == 1 and fixpoint
        val1, val2 = semiring
        dependent = {arg.position for arg in dependent_args}
        invariant = [
            arg
            for position, arg in enumerate(statement.arg.args)
            if position not in dependent
        ]
        if not fixpoint_fold and not all(
            _restricts(arg, val1, formats) for arg in invariant
        ):
            return None
        last = None
        if rewritten and not fixpoint_fold:
            last = Alias(gensym(f"{statement.tns.name}_last"))
        return MarkedStatement(val1, val2, dependent_args, fixpoint_fold, last)

    def _rewrite(self, bodies: tuple[Node, ...], peeled: bool = False) -> tuple[Node, ...]:
        """Rewrite bodies, copying operands in a peeled iteration and masking otherwise."""
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case FixpointLoop() if (rewritten := self._frontier_loop(statement)):
                    statements.extend(rewritten)
                case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                    loop = replace(statement, bodies=self._rewrite(loop_bodies))
                    if any(id(body) in self.marked for body in loop_bodies):
                        # Clone the peeled block so that statements continue to have
                        # unique ids. The peeled iteration runs in a copy of the
                        # loop which breaks after it, so a break in it leaves the
                        # loop. A fixpoint loop always runs its first iteration,
                        # as its copy does.
                        peeled_bodies = clone(self._rewrite(loop_bodies, peeled=True))
                        statements.append(
                            replace(statement, bodies=(*peeled_bodies, loop, Break()))
                        )
                    else:
                        statements.append(loop)
                case IfElse(_, if_bodies, else_bodies):
                    statements.append(
                        replace(
                            statement,
                            if_bodies=self._rewrite(if_bodies, peeled),
                            else_bodies=self._rewrite(else_bodies, peeled),
                        )
                    )
                # A reused copy is replaced by the updates of the previous
                # value of what it copies.
                case Einsum() if id(statement) in self.dropped:
                    pass
                case Einsum() if id(statement) in self.marked and peeled:
                    marked = self.marked[id(statement)]
                    for arg in marked.dependent_args:
                        # A reused copy writes an alias created already.
                        if arg.reused is None:
                            statements.extend(self._create(arg.prev, arg.access.tns))
                    statements.extend(
                        Einsum(
                            Literal(ffuncs.overwrite), arg.prev, arg.access.idxs, arg.access
                        )
                        for arg in marked.dependent_args
                    )
                    for arg in marked.dependent_args:
                        statements.extend(self._create_active_set(arg, marked))
                    statements.append(statement)
                    if marked.last is not None:
                        statements.extend(self._create(marked.last, statement.tns))
                        statements.append(
                            Einsum(
                                Literal(ffuncs.overwrite),
                                marked.last,
                                statement.idxs,
                                Access(statement.tns, statement.idxs),
                            )
                        )
                case Einsum() if id(statement) in self.marked:
                    statements.extend(
                        self._insert_active_set(statement, self.marked[id(statement)])
                    )
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _frontier_loop(self, loop: FixpointLoop) -> list[Node] | None:
        """The rewrite of a fixpoint loop whose body is a reduction S,
        T[out] f= g(X[idxs], L...), and its fold A[k] f= T[k] (or
        A[k] = f(T[k], A[k])) into an accumulator A, where the
        loop-dependent argument X of S is either A itself or a filter of A
        which the body writes first,

            X[k] = where(P(A[k]), A[k], val1)

        with P reading A only at k and scalars the loop does not write, into
        a loop which carries the active set of X, the entries of X that
        changed, and stops once it is empty. With value(k) the value X takes
        from A, A[k] or the filter:

            active[k] = value(k)
            X_prev[k] = value(k)
            changed[] = true
            while changed[]
                T'[out] f= g(active[idxs], L...)
                A[k] f= T'[k]
                active[k] = where(T'[k] != val1 and X_prev[k] != value(k), value(k), val1)
                X_prev[k] = where(active[k] != val1, value(k), X_prev[k])
                changed[] or= active[k] != val1
            end
            X[k] = value(k)

        X_prev[k] != value(k) is the change under the equality mode. val1 is
        the identity of f, so A only changes where T' holds an entry, and as
        X is A or a pointwise filter of it, so does X, and the active set is
        only compared there. The last statement leaves X with the filter of
        the final A, as the fixpoint loop does, and is left out when X is A.
        An entry which leaves the filter contributes val1, which g
        annihilates, so the update needs no contribution of it. The active
        set and T' are dense with byte map levels as their alternate formats,
        so FormatSwapping keeps them sparse while the active set is small,
        and every statement of an iteration then visits only the entries
        they hold, rather than comparing all of X with its previous value.
        None when loop is not of this form."""
        match loop.bodies:
            case (statement, fold):
                filtered = None
            case (filtered, statement, fold):
                pass
            case _:
                return None
        marked = self.marked.get(id(statement))
        if marked is None or not marked.fixpoint_fold:
            return None
        (arg,) = marked.dependent_args
        x = arg.access.tns
        if (
            arg.reused is not None
            or not isinstance(fold, Einsum)
            or not _is_fold_of_into(fold, statement.tns, statement.op)
        ):
            return None
        a, k = fold.tns, fold.idxs
        if filtered is None:
            if a != x:
                return None
            value: Expression = Access(x, k)
        else:
            value = self._filter_value(filtered, x, a, k, marked.val1, loop.bodies)
            if value is None:
                return None
        if not set(loop.tnss) <= {a, x}:
            return None
        x_fmt, t_fmt = self.formats[x], self.formats[statement.tns]
        if (
            x_fmt.ndim not in SWAPPED_NDIMS
            or t_fmt.ndim != x_fmt.ndim
            or self.formats[a].ndim != x_fmt.ndim
            or x_fmt.fill_value.value != marked.val1
            or t_fmt.fill_value.value != marked.val1
        ):
            return None

        val1 = Literal(marked.val1)
        overwrite = Literal(ffuncs.overwrite)
        active, prev = arg.active, arg.prev
        result = Alias(gensym(f"{statement.tns.name}_new"))
        changed = Alias(gensym("changed"))
        self.formats[changed] = fiber_ftype((), np.False_)
        statements: list[Node] = [
            *self._create(active, x, marked.val1, active=True),
            Einsum(overwrite, active, k, value),
            *self._create(prev, x),
            Einsum(overwrite, prev, k, value),
            *self._create(result, statement.tns, marked.val1, active=True),
            Einsum(overwrite, changed, (), Literal(True)),
        ]
        # Both carry their values from one iteration to the next, so a
        # fixpoint loop around this one compares them.
        self.recomputed.discard(active)
        self.recomputed.discard(result)
        update = replace(self._masked_input_update(statement, marked), tns=result)
        reached = _call(ffuncs.ne, Access(result, k), val1)
        moved = self._changed(Access(prev, k), value)
        is_active = _call(ffuncs.ne, Access(active, k), val1)
        body = (
            update,
            Einsum(statement.op, a, k, Access(result, k)),
            Einsum(
                overwrite,
                active,
                k,
                _call(
                    ffuncs.where,
                    _call(ffuncs.logical_and, reached, moved),
                    value,
                    val1,
                ),
            ),
            Einsum(
                overwrite,
                prev,
                k,
                _call(ffuncs.where, is_active, value, Access(prev, k)),
            ),
            Einsum(Literal(ffuncs.logical_or), changed, (), is_active),
        )
        statements.append(While(Access(changed, ()), body))
        if filtered is not None:
            statements.append(Einsum(overwrite, x, k, value))
        return statements

    @staticmethod
    def _filter_value(
        statement: Node,
        x: Alias,
        a: Alias,
        k: tuple,
        val1: Any,
        bodies: tuple[Node, ...],
    ) -> Expression | None:
        """The value of statement when it filters A into X,
        X[k] = where(P(A[k]), A[k], val1), with P reading A only at k and
        otherwise scalars which bodies do not write, and None otherwise."""
        match statement:
            case Einsum(Literal(op), tns, idxs, Call(Literal(where), (cond, kept, Literal(other)))) if (
                op is ffuncs.overwrite
                and where is ffuncs.where
                and tns == x
                and tns != a
                and idxs == k
                and kept == Access(a, k)
                and np.array_equal(other, val1)
            ):
                pass
            case _:
                return None
        written = {
            alias
            for body in nested_statements(bodies)
            for alias in get_definitions_in_stmt(body)
        } - {a}
        for access in expression_accesses(cond):
            if access == Access(a, k):
                continue
            if access.idxs or access.tns in written:
                return None
        return statement.arg

    def _create(
        self,
        tns: Alias,
        source: Alias,
        fill: Any = None,
        active: bool = False,
    ) -> list[Node]:
        """The creation of tns in the format of source, with fill if given.
        An active set takes byte map levels instead, which only store the
        entries that changed. An active vector or matrix is dense, with the
        byte map levels as its alternate format, so FormatSwapping keeps it
        in whichever suits its density. The creation of an active set is
        kept, as a later iteration or the buffer FormatSwapping creates
        reads it, so its extents are scalars, which its lowering takes. When
        source is a scalar, so is tns, which needs no creation."""
        fmt = self.formats[source]
        if fill is not None:
            fmt = with_fill(fmt, np.asarray(fill)[()])
        if active and fmt.ndim > 0:
            # Each iteration writes an active set from the values of the loop
            # before reading it.
            self.recomputed.add(tns)
            fill_value = fmt.fill_value.value
            fmt = fiber_ftype(byte_map_levels(fmt.ndim), fill_value)
            if fmt.ndim in SWAPPED_NDIMS:
                dense = fiber_ftype(("Dense",) * fmt.ndim, fill_value)
                self.alternate_formats[tns] = (dense, fmt)
                fmt = dense
        self.formats[tns] = fmt
        if fmt.ndim == 0:
            return []
        if not active:
            return [create_like(tns, source, fmt.ndim)]
        statements: list[Node] = []
        extents: list[Access] = []
        for k in range(fmt.ndim):
            definition, extent = define_extent(source, k, self.formats)
            statements.append(definition)
            extents.append(extent)
        return [*statements, Allocation(tns, tuple(extents))]

    def _create_active_set(
        self, arg: LoopDependentArg, marked: MarkedStatement
    ) -> list[Node]:
        """The creation of the active set of arg."""
        fill = marked.val1 if marked.fixpoint_fold else False
        return self._create(arg.active, arg.access.tns, fill, active=True)

    def _changed(self, prev: Access, current: Access) -> Expression:
        """Whether current changed from prev under the equality mode. The
        relative threshold multiplies rather than divides, so a prev of 0
        needs no division by it."""
        if self.mode == STRICT:
            return _call(ffuncs.ne, prev, current)
        moved = _call(ffuncs.abs, _call(ffuncs.sub, prev, current))
        threshold = Literal(self.threshold)
        if self.mode == L1_NORM_THRESHOLD:
            return _call(ffuncs.gt, moved, threshold)
        return _call(
            ffuncs.gt, moved, _call(ffuncs.mul, threshold, _call(ffuncs.abs, prev))
        )

    def _write_active_set(
        self, arg: LoopDependentArg, marked: MarkedStatement
    ) -> tuple[Einsum, Einsum]:
        """Write the active set of arg, and copy the entries it marks to the
        prev alias of arg. On the fast path the active set holds the changed
        entries of arg, and otherwise whether they changed."""
        idxs = arg.access.idxs
        overwrite = Literal(ffuncs.overwrite)
        val1 = Literal(marked.val1)
        changed = self._changed(Access(arg.prev, idxs), arg.access)
        if marked.fixpoint_fold:
            mask: Expression = _call(ffuncs.where, changed, arg.access, val1)
            is_active: Expression = _call(ffuncs.ne, Access(arg.active, idxs), val1)
        else:
            mask = changed
            is_active = Access(arg.active, idxs)
        masked_copy = _call(ffuncs.where, is_active, arg.access, Access(arg.prev, idxs))
        return (
            Einsum(overwrite, arg.active, idxs, mask),
            Einsum(
                overwrite,
                arg.prev,
                idxs,
                masked_copy,
                metadata=((PREVIOUS_VALUE, arg.access.tns),),
            ),
        )

    def _insert_active_set(
        self, statement: Einsum, marked: MarkedStatement
    ) -> list[Node]:
        statements: list[Node] = []
        for arg in marked.dependent_args:
            statements.extend(self._write_active_set(arg, marked))
        # The fold of the result into its accumulator follows the statement,
        # so the update needs no active result nor merge.
        if marked.fixpoint_fold:
            statements.append(self._masked_input_update(statement, marked))
            return statements

        new = Alias(gensym(f"{statement.tns.name}_new"))
        merged = Alias(gensym(f"{statement.tns.name}_merged"))
        statements.extend(self._create(new, statement.tns))
        # The merge reads A, so it writes a fresh alias which is copied back.
        statements.extend(self._create(merged, statement.tns))
        nonfill_statements, nonfill = self._nonfill_masks(statement, marked)
        statements.extend(nonfill_statements)
        result = Alias(gensym("active_result"))
        statements.extend(
            self._create(result, statement.tns, False, active=True)
        )
        statements.extend(
            self._masked_update(statement, marked, result, nonfill, new, merged)
        )
        out = statement.idxs
        if marked.last is not None:
            statements.append(
                Einsum(Literal(ffuncs.overwrite), marked.last, out, Access(merged, out))
            )
        statements.append(
            Einsum(Literal(ffuncs.overwrite), statement.tns, out, Access(merged, out))
        )
        return statements

    def _masked_input_update(
        self, statement: Einsum, marked: MarkedStatement
    ) -> Einsum:
        """The statement with its single loop-dependent argument replaced by
        its active set, which holds its changed entries and val1 elsewhere."""
        call = statement.arg
        assert isinstance(call, Call)
        (arg,) = marked.dependent_args
        args = list(call.args)
        args[arg.position] = Access(arg.active, arg.access.idxs)
        return replace(statement, arg=Call(call.op, tuple(args)))

    def _nonfill_masks(
        self, statement: Einsum, marked: MarkedStatement
    ) -> tuple[list[Node], list[Access]]:
        """The statements writing the masks of the loop-invariant arguments of
        statement, which mark the entries they store, and the accesses of the
        masks."""
        call = statement.arg
        assert isinstance(call, Call)
        dependent = {arg.position for arg in marked.dependent_args}
        statements: list[Node] = []
        masks: list[Access] = []
        for position, arg in enumerate(call.args):
            if position in dependent:
                continue
            assert isinstance(arg, Access)
            mask = Alias(gensym(f"{arg.tns.name}_nonfill"))
            statements.extend(self._create(mask, arg.tns, False))
            is_stored = _call(ffuncs.ne, arg, Literal(marked.val1))
            statements.append(Einsum(Literal(ffuncs.overwrite), mask, arg.idxs, is_stored))
            masks.append(Access(mask, arg.idxs))
        return statements, masks

    def _masked_update(
        self,
        statement: Einsum,
        marked: MarkedStatement,
        active_result: Alias,
        nonfill: list[Access],
        new: Alias,
        merged: Alias,
    ) -> tuple[Node, ...]:
        """Compute the update of statement on the entries the active sets of
        its arguments reach where the masks nonfill hold, which active_result
        marks."""
        call = statement.arg
        assert isinstance(call, Call)
        f_op, g_op = statement.op, call.op
        val1, val2 = Literal(marked.val1), Literal(marked.val2)
        changed = [Access(arg.active, arg.access.idxs) for arg in marked.dependent_args]
        reached = _chain(ffuncs.logical_and, [_chain(ffuncs.logical_or, changed), *nonfill])

        out = statement.idxs
        mark = Einsum(Literal(ffuncs.logical_or), active_result, out, reached)
        # Without reduced indices the mark would fold into the last active
        # result, so it overwrites it instead.
        if mark.is_inplace:
            mark = replace(mark, op=Literal(ffuncs.overwrite))
        is_output_active = Access(active_result, out)
        mask = _call(ffuncs.where, is_output_active, val2, val1)
        last = statement.tns if marked.last is None else marked.last
        merge = _call(ffuncs.where, is_output_active, Access(new, out), Access(last, out))
        return (
            mark,
            Einsum(f_op, new, out, Call(g_op, (mask, *call.args))),
            Einsum(Literal(ffuncs.overwrite), merged, out, merge),
        )
