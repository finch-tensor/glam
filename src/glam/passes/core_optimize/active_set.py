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

A continue in B1 would run B1 again, so loops whose bodies contain a continue
cannot be peeled and we do not apply the active set optimization to them.

In block B1 every loop-dependent argument X[idxs] is copied into
X_prev[idxs] = X[idxs] right before the active set eligible statement and
its active set is created. The active sets are created in B1 rather than in
B2, since their extents must be scalars for them to live across iterations.

Then in block B2 we actually introduce active sets. Each X has a sparse
active set, which only stores the entries of X which changed:
    active[idxs] = where(X_prev[idxs] != X[idxs], val2, val1)
    X_prev[idxs] = where(active[idxs] != val1, X[idxs], X_prev[idxs])

The copy is a masked write, so it only visits the entries active stores.

The update then runs on the outputs the active sets reach, which a sparse
active result marks:
    active_result[out] f= g(args with each X replaced by its active set)
    A_new[out] f= g(where(active_result[out] != val1, val2, val1), args...)
    A_merged[out] = where(active_result[out] != val1, A_new[out], A[out])
after which A[out] = A_merged[out].

When the statement has a single loop-dependent argument X which
FixpointAnalysisPass finds only moves in the direction of f, as in
fixpoint computations, a changed entry of X replaces its last contribution
to A, so the update skips the active result and folds the contributions
of the changed entries, which its active set marks, into A instead:
    A_new[out] f= g(where(active[idxs] != val1, val2, val1), args...)
    A_merged[out] = f(A[out], A_new[out])

A copy Y[idxs] = X[idxs] earlier in the loop body which
ReusableCopiesAnalysisPass finds reusable by the statement is dropped, and
Y is X_prev. Everywhere after the copy, Y then still holds the value X had
when the statement started.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the allocations in B2 out 
of the loop.
"""

from __future__ import annotations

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
    Continue,
    Einsum,
    Function,
    Expression,
    IfElse,
    Allocation,
    Literal,
    Node,
    While,
)
from ...ir.formats import fiber_ftype, level_names, with_fill
from ...ir.semirings import SEMIRINGS
from ..core_analyze.fixpoint_analysis import FixpointAnalysisPass
from ..core_analyze.loop_dependence_analysis import (
    LoopDependenceAnalysisPass,
    LoopDependenceInfo,
)
from ..passes import Pass, GlamPassContext
from ..core_analyze.reusable_copies import ReusableCopies, ReusableCopiesAnalysisPass
from ..utils import create_like, define_extent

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
    # Whether the update folds the changed entries of its single
    # argument into the last value of the statement.
    relaxed: bool


def _clone(bodies: tuple[Node, ...]) -> tuple[Node, ...]:
    """Return new statements equal to bodies, so no statement appears twice."""
    statements: list[Node] = []
    for statement in bodies:
        match statement:
            case While(_, loop_bodies):
                statements.append(replace(statement, bodies=_clone(loop_bodies)))
            case IfElse(_, if_bodies, else_bodies):
                statements.append(
                    replace(
                        statement,
                        if_bodies=_clone(if_bodies),
                        else_bodies=_clone(else_bodies),
                    )
                )
            case _:
                statements.append(replace(statement))
    return tuple(statements)


def does_continue_exist_in_loop(bodies: tuple[Node, ...]) -> bool:
    """Return whether bodies contain a continue of their loop."""
    for statement in bodies:
        match statement:
            case Continue():
                return True
            case IfElse(_, if_bodies, else_bodies):
                if does_continue_exist_in_loop(if_bodies) or does_continue_exist_in_loop(
                    else_bodies
                ):
                    return True
    return False


# The levels of the active sets of vectors and matrices, which only store the
# entries that changed.
ACTIVE_SET_LEVELS = {1: ("SparseByteMap",), 2: ("Dense", "SparseByteMap")}


def _prev(arg: Access, reused: Einsum | None) -> Alias:
    """The alias of the copy reused, or a fresh one when there is none."""
    if reused is None:
        return Alias(gensym(f"{arg.tns.name}_prev"))
    return reused.tns


def _call(op: Any, *args: Expression) -> Call:
    return Call(Literal(op), args)


class ActiveSetPass(Pass[Function]):
    """Pass that masks semiring Einsums in loops with active sets."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        self.reusable = context.get_result(ReusableCopiesAnalysisPass)
        self.fixpoint = context.get_result(FixpointAnalysisPass)
        self.formats = context.formats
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
                        self.fixpoint.get(id(statement), set()),
                    )
                    if marked is not None:
                        self.marked[id(statement)] = marked
                # Loops with a continue are not peeled, so nothing directly
                # within them is marked.
                case While(_, loop_bodies):
                    self._mark_active_set_eligible_stmt(
                        loop_bodies, in_loop=not does_continue_exist_in_loop(loop_bodies)
                    )
                case IfElse(_, if_bodies, else_bodies):
                    self._mark_active_set_eligible_stmt(if_bodies, in_loop=False)
                    self._mark_active_set_eligible_stmt(else_bodies, in_loop=False)

    @staticmethod
    def _mark(
        statement: Einsum,
        loop_dependence: LoopDependenceInfo,
        reusable: dict[Alias, Einsum],
        fixpoint: set[Alias],
    ) -> MarkedStatement | None:
        """Return how to mask statement, or None if it is left unchanged.
        reusable holds the copies statement may reuse, by the alias each
        copies, and fixpoint the arguments which only move in the direction
        of its reduction."""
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
        relaxed = len(dependent_args) == 1 and dependent_args[0].access.tns in fixpoint
        return MarkedStatement(*semiring, dependent_args, relaxed)

    def _rewrite(self, bodies: tuple[Node, ...], peeled: bool = False) -> tuple[Node, ...]:
        """Rewrite bodies, copying operands in a peeled iteration and masking otherwise."""
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case While(cond, loop_bodies):
                    loop = replace(statement, bodies=self._rewrite(loop_bodies))
                    if any(id(body) in self.marked for body in loop_bodies):
                        # Clone the peeled block so that statements continue to have
                        # unique ids.
                        peeled_bodies = _clone(self._rewrite(loop_bodies, peeled=True))
                        statements.append(While(cond, (*peeled_bodies, loop, Break())))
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
                case Einsum() if id(statement) in self.marked:
                    statements.extend(
                        self._insert_active_set(statement, self.marked[id(statement)])
                    )
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _create(
        self,
        tns: Alias,
        source: Alias,
        fill: Any = None,
        levels: dict[int, tuple[str, ...]] | None = None,
    ) -> tuple[Allocation, ...]:
        """The creation of tns in the format of source, with fill if given.
        An active result takes the levels of levels for its number of dimensions
        instead. When source is a scalar, so is tns, which needs no
        creation."""
        fmt = self.formats[source]
        if fill is not None:
            fmt = with_fill(fmt, np.asarray(fill)[()])
        if levels is not None:
            fmt = fiber_ftype(levels.get(fmt.ndim, level_names(fmt)), fmt.fill_value.value)
        self.formats[tns] = fmt
        if fmt.ndim == 0:
            return ()
        return (create_like(tns, source, fmt.ndim),)

    def _create_active_set(
        self, arg: LoopDependentArg, marked: MarkedStatement
    ) -> list[Node]:
        """The creation of the active set of arg. A later iteration reads it,
        so its extents are scalars, which the lowering of a creation it keeps
        takes."""
        source = arg.access.tns
        self._create(arg.active, source, marked.val1, ACTIVE_SET_LEVELS)
        statements: list[Node] = []
        extents: list[Access] = []
        for k in range(self.formats[source].ndim):
            definition, extent = define_extent(source, k, self.formats)
            statements.append(definition)
            extents.append(extent)
        if extents:
            statements.append(Allocation(arg.active, tuple(extents)))
        return statements

    def _write_active_set(
        self, arg: LoopDependentArg, marked: MarkedStatement
    ) -> tuple[Einsum, Einsum]:
        """Write the active set of arg, and copy the entries it marks to the
        prev alias of arg."""
        idxs = arg.access.idxs
        overwrite = Literal(ffuncs.overwrite)
        changed = _call(ffuncs.ne, Access(arg.prev, idxs), arg.access)
        mask = _call(ffuncs.where, changed, Literal(marked.val2), Literal(marked.val1))
        is_active = _call(ffuncs.ne, Access(arg.active, idxs), Literal(marked.val1))
        masked_copy = _call(ffuncs.where, is_active, arg.access, Access(arg.prev, idxs))
        return (
            Einsum(overwrite, arg.active, idxs, mask),
            Einsum(overwrite, arg.prev, idxs, masked_copy),
        )

    def _insert_active_set(
        self, statement: Einsum, marked: MarkedStatement
    ) -> list[Node]:
        statements: list[Node] = []
        for arg in marked.dependent_args:
            statements.extend(self._write_active_set(arg, marked))

        new = Alias(gensym(f"{statement.tns.name}_new"))
        merged = Alias(gensym(f"{statement.tns.name}_merged"))
        statements.extend(self._create(new, statement.tns))
        # The merge reads A, so it writes a fresh alias which is copied back.
        statements.extend(self._create(merged, statement.tns))
        # A relaxed update reads no active result.
        if marked.relaxed:
            statements.extend(self._relaxed_update(statement, marked, new, merged))
        else:
            result = Alias(gensym("active_result"))
            statements.extend(
                self._create(result, statement.tns, levels=ACTIVE_SET_LEVELS)
            )
            statements.extend(
                self._masked_update(statement, marked, result, new, merged)
            )
        out = statement.idxs
        statements.append(
            Einsum(Literal(ffuncs.overwrite), statement.tns, out, Access(merged, out))
        )
        return statements

    def _relaxed_update(
        self,
        statement: Einsum,
        marked: MarkedStatement,
        new: Alias,
        merged: Alias,
    ) -> tuple[Node, ...]:
        """Compute the contributions of the entries of the single argument of
        statement which its active set marks, and fold them into its last
        value."""
        call = statement.arg
        assert isinstance(call, Call)
        (arg,) = marked.dependent_args
        val1, val2 = Literal(marked.val1), Literal(marked.val2)
        is_changed = _call(ffuncs.ne, Access(arg.active, arg.access.idxs), val1)
        mask = _call(ffuncs.where, is_changed, val2, val1)
        out = statement.idxs
        fold = Call(statement.op, (Access(statement.tns, out), Access(new, out)))
        return (
            Einsum(statement.op, new, out, Call(call.op, (mask, *call.args))),
            Einsum(Literal(ffuncs.overwrite), merged, out, fold),
        )

    def _masked_update(
        self,
        statement: Einsum,
        marked: MarkedStatement,
        active_result: Alias,
        new: Alias,
        merged: Alias,
    ) -> tuple[Node, ...]:
        """Compute the update of statement on the entries the active sets of
        its arguments mark, which active_result marks."""
        call = statement.arg
        assert isinstance(call, Call)
        f_op, g_op = statement.op, call.op
        val1, val2 = Literal(marked.val1), Literal(marked.val2)
        swapped_args = list(call.args)
        for arg in marked.dependent_args:
            swapped_args[arg.position] = Access(arg.active, arg.access.idxs)

        out = statement.idxs
        is_output_active = _call(ffuncs.ne, Access(active_result, out), val1)
        mask = _call(ffuncs.where, is_output_active, val2, val1)
        merge = _call(
            ffuncs.where, is_output_active, Access(new, out), Access(statement.tns, out)
        )
        return (
            Einsum(f_op, active_result, out, Call(g_op, tuple(swapped_args))),
            Einsum(f_op, new, out, Call(g_op, (mask, *call.args))),
            Einsum(Literal(ffuncs.overwrite), merged, out, merge),
        )
