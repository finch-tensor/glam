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
X_prev[idxs] = X[idxs] right before the active set eligible statement

Then in block B2 we actually introduce active sets:
    active[idxs] = where(X_prev[idxs] != X[idxs], val2, val1)
    active_stored = stored(active)
    X_stored = stored(X)
    masked_copy[] = active_stored[] <= MASKED_COPY_THRESHOLD * X_stored[]
    if masked_copy[]
        X_prev[idxs] = where(active[idxs] != val1, X[idxs], X_prev[idxs])
    else
        X_prev[idxs] = X[idxs]
    end
    active_result[out] f= g(args with each X replaced by its active set)
    A_new[out] f= g(where(active_result[out] != val1, val2, val1), args...)
    A_merged[out] = where(active_result[out] != val1, A_new[out], A[out])
    A[out] = A_merged[out]

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the allocations in B2 out 
of the loop.

The copy introduced by this pass X_prev[idxs] = X[idxs] can be expensive
especially in the case of dense tensors, to avoid the overhead of the cost
we performed masked copies where the active set is used as a mask. However,
masked copies are inefficient if the size of the sparse mask is greater than
a certain threshold. So we do a variable dispatch by using the size of the
tensor and the nnz in masks to decide between a full copy and masked copy.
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
    CustomConstructor,
    Einsum,
    Function,
    IfElse,
    Allocation,
    Literal,
    Node,
    While,
)
from ...ir.formats import fiber_ftype, level_names, with_fill
from ...ir.semirings import SEMIRINGS
from ..core_analyze.loop_dependence_analysis import (
    LoopDependenceAnalysisPass,
    LoopDependenceInfo,
)
from ..core_analyze.verify_custom_constructors import STORED_FORMAT
from ..passes import Pass, GlamPassContext
from ..utils import create_like, scalar_format

# The largest fraction of the entries of X that may have changed for X_prev
# to be updated by a masked copy rather than a plain copy.
MASKED_COPY_THRESHOLD = 0.02

# The levels of the operands whose copies choose between a masked and a plain
# copy. Any other operand is always copied in full.
DISPATCHED_LEVELS = frozenset({("Dense",), ("Dense", "Dense")})

# The levels of active sets, by the number of dimensions of their operand.
ACTIVE_SET_LEVELS = {1: ("SparseByteMap",), 2: ("Dense", "SparseByteMap")}


@dataclass
class LoopDependentArg:
    """An argument of a marked statement that is defined in its loop."""

    position: int
    access: Access
    prev: Alias


@dataclass
class MarkedStatement:
    """A semiring Einsum that the pass masks with active sets."""

    val1: Any
    val2: Any
    dependent_args: list[LoopDependentArg]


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


class ActiveSetPass(Pass[Function]):
    """Pass that masks semiring Einsums in loops with active sets."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        self.formats = context.formats
        self.marked: dict[int, MarkedStatement] = {}
        self._mark_active_set_eligible_stmt(program.body.bodies, in_loop=False)
        if not self.marked:
            return program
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
                    marked = self._mark(statement, self.loop_dependence)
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
        statement: Einsum, loop_dependence: LoopDependenceInfo
    ) -> MarkedStatement | None:
        """Return how to mask statement, or None if it is left unchanged."""
        if statement.is_inplace or not isinstance(statement.arg, Call):
            return None
        semiring = SEMIRINGS.get((statement.op.val, statement.arg.op.val))
        if semiring is None:
            return None

        loop_dependent = loop_dependence.get_loop_dependent_args(statement)
        dependent_args = [
            LoopDependentArg(position, arg, Alias(gensym(f"{arg.tns.name}_prev")))
            for position, arg in enumerate(statement.arg.args)
            if isinstance(arg, Access) and arg.tns in loop_dependent
        ]
        if not dependent_args:
            return None
        return MarkedStatement(*semiring, dependent_args)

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
                case Einsum() if id(statement) in self.marked and peeled:
                    marked = self.marked[id(statement)]
                    for arg in marked.dependent_args:
                        statements.extend(self._create(arg.prev, arg.access.tns))
                    statements.extend(
                        Einsum(
                            Literal(ffuncs.overwrite), arg.prev, arg.access.idxs, arg.access
                        )
                        for arg in marked.dependent_args
                    )
                    statements.append(statement)
                case Einsum() if id(statement) in self.marked:
                    statements.extend(
                        self._insert_active_set(statement, self.marked[id(statement)])
                    )
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _create(
        self, tns: Alias, source: Alias, fill: Any = None
    ) -> tuple[Allocation, ...]:
        """The creation of tns in the format of source, with fill if given.
        When source is a scalar, so is tns, which needs no creation."""
        fmt = self.formats[source]
        if fill is not None:
            fmt = with_fill(fmt, np.asarray(fill)[()])
        self.formats[tns] = fmt
        if fmt.ndim == 0:
            return ()
        return (create_like(tns, source, fmt.ndim),)

    def _create_active(
        self, active: Alias, source: Alias, fill: Any
    ) -> tuple[Allocation, ...]:
        """The creation of the active set of source, filled with fill, which
        is sparse so that it stores only the active entries."""
        ndim = self.formats[source].ndim
        if ndim == 0:
            return self._create(active, source, fill)
        self.formats[active] = fiber_ftype(
            ACTIVE_SET_LEVELS[ndim], np.asarray(fill)[()]
        )
        return (create_like(active, source, ndim),)

    def _stored(self, tns: Alias) -> tuple[CustomConstructor, Access]:
        """The count of the entries tns stores into a fresh scalar, and the
        scalar."""
        count = Alias(gensym(f"{tns.name}_stored"))
        self.formats[count] = STORED_FORMAT
        return CustomConstructor(count, Literal("stored"), (tns,)), Access(count, ())

    def _copy_prev(
        self, arg: LoopDependentArg, active: Alias, val1: Literal
    ) -> list[Node]:
        """The copy of arg into its prev alias: of only the entries active
        marks when it stores at most MASKED_COPY_THRESHOLD of the entries arg
        stores, and of all of them otherwise. Only operands with
        DISPATCHED_LEVELS choose, and the others are always copied in full."""
        overwrite = Literal(ffuncs.overwrite)
        idxs = arg.access.idxs
        plain = Einsum(overwrite, arg.prev, idxs, arg.access)
        if level_names(self.formats[arg.access.tns]) not in DISPATCHED_LEVELS:
            return [plain]
        is_active = Call(Literal(ffuncs.ne), (Access(active, idxs), val1))
        masked = Einsum(
            overwrite,
            arg.prev,
            idxs,
            Call(
                Literal(ffuncs.where),
                (is_active, arg.access, Access(arg.prev, idxs)),
            ),
        )
        count_active, active_stored = self._stored(active)
        count_arg, arg_stored = self._stored(arg.access.tns)
        threshold = Call(
            Literal(ffuncs.mul), (Literal(MASKED_COPY_THRESHOLD), arg_stored)
        )
        few_active = Call(Literal(ffuncs.le), (active_stored, threshold))
        flag = Alias(gensym("masked_copy"))
        self.formats[flag] = scalar_format(few_active, self.formats)
        return [
            count_active,
            count_arg,
            Einsum(overwrite, flag, (), few_active),
            IfElse(Access(flag, ()), (masked,), (plain,)),
        ]

    def _insert_active_set(
        self, statement: Einsum, marked: MarkedStatement
    ) -> list[Node]:
        call = statement.arg
        assert isinstance(call, Call)
        f_op, g_op = statement.op, call.op
        overwrite = Literal(ffuncs.overwrite)
        val1, val2 = Literal(marked.val1), Literal(marked.val2)

        # Initialize active sets and copy the changed entries into the prev aliases
        statements: list[Node] = []
        swapped_args = list(call.args)
        for arg in marked.dependent_args:
            idxs = arg.access.idxs
            active = Alias(gensym("active"))
            statements.extend(
                self._create_active(active, arg.access.tns, marked.val1)
            )
            changed = Call(Literal(ffuncs.ne), (Access(arg.prev, idxs), arg.access))
            statements.append(
                Einsum(
                    overwrite, active, idxs, Call(Literal(ffuncs.where), (changed, val2, val1))
                )
            )
            statements.extend(self._copy_prev(arg, active, val1))
            swapped_args[arg.position] = Access(active, idxs)

        # Compute output active set
        out = statement.idxs
        active_result = Alias(gensym("active_result"))
        statements.extend(self._create(active_result, statement.tns))
        statements.append(
            Einsum(f_op, active_result, out, Call(g_op, tuple(swapped_args)))
        )
        is_output_active = Call(Literal(ffuncs.ne), (Access(active_result, out), val1))

        # Compute result using active set
        new = Alias(gensym(f"{statement.tns.name}_new"))
        statements.extend(self._create(new, statement.tns))
        mask = Call(Literal(ffuncs.where), (is_output_active, val2, val1))
        statements.append(
            Einsum(f_op, new, out, Call(g_op, (mask, *call.args)))
        )
        # The merge reads A, so it writes a fresh alias which is copied back.
        merged = Alias(gensym(f"{statement.tns.name}_merged"))
        statements.extend(self._create(merged, statement.tns))
        statements.append(
            Einsum(
                overwrite,
                merged,
                out,
                Call(
                    Literal(ffuncs.where),
                    (is_output_active, Access(new, out), Access(statement.tns, out)),
                ),
            )
        )
        statements.append(Einsum(overwrite, statement.tns, out, Access(merged, out)))
        return statements
