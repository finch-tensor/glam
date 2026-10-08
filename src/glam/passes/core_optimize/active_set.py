"""Active Set Optimization Pass

A statement A[out] f= g(args...) inside a loop, where f and g form a semiring
<f, g, val1, val2>, only needs to recompute the outputs reached from operand
entries that changed since the statement last ran. For every loop-dependent
argument X[idxs] in the loop, the pass keeps a copy X_prev and rewrites the 
statement to

    active[idxs] = where(X_prev[idxs] != X[idxs], val2, val1)
    X_prev[idxs] = X[idxs]
    active_result[out] f= g(args with each X replaced by its active set)
    A_new[out] f= g(where(active_result[out] != val1, val2, val1), args...)
    A[out] = where(active_result[out] != val1, A_new[out], A[out])

with X_prev[idxs] = full(<shape of X>, <fill of X>) inserted before the loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.glam_nodes import (
    Access,
    Alias,
    Body,
    Call,
    Einsum,
    Expression,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)
from ...ir.glam_op import full
from ..core_analyze.fill_analysis import DYNAMIC, FillInfo, StaticFillAnalysisPass
from ..core_analyze.loop_dependence_analysis import (
    LoopDependenceAnalysisPass,
    LoopDependenceInfo,
)
from ..core_analyze.shape_analysis import ShapeAnalysisPass, ShapeInfo, get_einsums
from ..passes import Pass, PassContext

# (f, g) -> (val1, val2): identity of f / annihilator of g, identity of g.
SEMIRINGS: dict[tuple[Any, Any], tuple[Any, Any]] = {
    (ffuncs.add, ffuncs.mul): (0, 1),
    (ffuncs.min, ffuncs.add): (math.inf, 0),
    (ffuncs.max, ffuncs.add): (-math.inf, 0),
}

@dataclass
class LoopDependentArg:
    """An argument of a marked statement that is defined in its loop."""

    position: int
    access: Access
    prev: Alias
    shape: tuple[Expression, ...]
    fill: Any


@dataclass
class MarkedStatement:
    """A semiring Einsum that the pass masks with active sets."""

    val1: Any
    val2: Any
    dependent_args: list[LoopDependentArg]


def _mark_active_set_eligible_stmt(
    statement: Einsum,
    loop_dependence: LoopDependenceInfo,
    shape_info: ShapeInfo,
    fill_info: FillInfo,
) -> MarkedStatement | None:
    """Return how to mask statement, or None if it is left unchanged."""
    if not isinstance(statement.arg, Call):
        return None
    semiring = SEMIRINGS.get((statement.op.val, statement.arg.op.val))
    if semiring is None:
        return None
    # The merge reads A, so it must be defined before the first iteration.
    if not loop_dependence.is_defined_outside_loop(statement, statement.tns):
        return None

    loop_dependent = loop_dependence.get_loop_dependent_args(statement)
    dependent_args: list[LoopDependentArg] = []
    for position, arg in enumerate(statement.arg.args):
        if not isinstance(arg, Access) or arg.tns not in loop_dependent:
            continue
        shape = shape_info.get_shape(arg.tns)
        fill = fill_info.get_fill(arg.tns)
        # full takes a single size, so only scalars and vectors are copied.
        if (
            shape is None
            or len(shape) > 1
            or len(shape) != len(arg.idxs)
            or any(size is None for size in shape)
            or fill is DYNAMIC
        ):
            return None
        prev = Alias(gensym(f"{arg.tns.name}_prev"))
        dependent_args.append(LoopDependentArg(position, arg, prev, shape, fill))

    if not dependent_args:
        return None
    return MarkedStatement(*semiring, dependent_args)


def _initialize_prev(arg: LoopDependentArg) -> Einsum:
    """Return X_prev[idxs] = full(<shape of X>, <fill of X>)."""
    size = arg.shape[0] if arg.shape else Literal(())
    return Einsum(
        Literal(ffuncs.overwrite),
        arg.prev,
        arg.access.idxs,
        Call(Literal(full), (size, Literal(arg.fill))),
    )


class ActiveSetPass(Pass[Function]):
    """Pass that masks semiring Einsums in loops with active sets."""

    def run(self, program: Function, context: PassContext) -> Function:
        loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        shape_info = context.get_result(ShapeAnalysisPass)
        fill_info = context.get_result(StaticFillAnalysisPass)
        self.marked: dict[int, MarkedStatement] = {}
        for statement in get_einsums(program.body.bodies):
            marked = _mark_active_set_eligible_stmt(
                statement, loop_dependence, shape_info, fill_info
            )
            if marked is not None:
                self.marked[id(statement)] = marked
        if not self.marked:
            return program
        return replace(program, body=Body(self._rewrite(program.body.bodies)))

    def _marked_in_loop(self, bodies: tuple[Node, ...]) -> list[MarkedStatement]:
        """Return the marked statements of a loop body, outside nested loops."""
        marked: list[MarkedStatement] = []
        for statement in bodies:
            match statement:
                case Einsum() if id(statement) in self.marked:
                    marked.append(self.marked[id(statement)])
                case IfElse(_, if_bodies, else_bodies):
                    marked.extend(self._marked_in_loop(if_bodies))
                    marked.extend(self._marked_in_loop(else_bodies))
        return marked

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case While(_, loop_bodies):
                    for marked in self._marked_in_loop(loop_bodies):
                        statements.extend(map(_initialize_prev, marked.dependent_args))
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
                case Einsum() if id(statement) in self.marked:
                    statements.extend(self._mask(statement, self.marked[id(statement)]))
                case _:
                    statements.append(statement)
        return tuple(statements)

    @staticmethod
    def _mask(statement: Einsum, marked: MarkedStatement) -> list[Einsum]:
        overwrite = Literal(ffuncs.overwrite)
        val1, val2 = Literal(marked.val1), Literal(marked.val2)
        call = statement.arg
        assert isinstance(call, Call)

        statements: list[Einsum] = []
        swapped_args = list(call.args)
        for arg in marked.dependent_args:
            idxs = arg.access.idxs
            active = Alias(gensym("active"))
            changed = Call(Literal(ffuncs.ne), (Access(arg.prev, idxs), arg.access))
            statements.append(
                Einsum(
                    overwrite, active, idxs, Call(Literal(ffuncs.where), (changed, val2, val1))
                )
            )
            # The copy holds the value this statement reads, so the next
            # iteration sees what changed since then, including its own update.
            statements.append(Einsum(overwrite, arg.prev, idxs, arg.access))
            swapped_args[arg.position] = Access(active, idxs)

        out = statement.idxs
        active_result = Alias(gensym("active_result"))
        statements.append(
            Einsum(statement.op, active_result, out, Call(call.op, tuple(swapped_args)))
        )
        is_active = Call(Literal(ffuncs.ne), (Access(active_result, out), val1))

        new = Alias(gensym(f"{statement.tns.name}_new"))
        mask = Call(Literal(ffuncs.where), (is_active, val2, val1))
        statements.append(
            Einsum(statement.op, new, out, Call(call.op, (mask, *call.args)))
        )
        statements.append(
            Einsum(
                overwrite,
                statement.tns,
                out,
                Call(
                    Literal(ffuncs.where),
                    (is_active, Access(new, out), Access(statement.tns, out)),
                ),
            )
        )
        return statements
