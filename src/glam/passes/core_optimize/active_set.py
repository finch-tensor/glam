"""Active Set Optimization Pass

Masks a reduction T[out] f= g(args...) in a while loop, over a semiring
<f, g, val1, val2> with f idempotent, whose result is only folded into an
accumulator, A[out] f= T[out]. Together they compute
A = f(A, f_red(g(args...))), so T may leave out the contributions of entries
of the loop-dependent arguments that did not change since the last
iteration, as A already holds them.

The loop is peeled: its first iteration creates X_prev = X and the active
set of each loop-dependent argument X, and the remaining iterations mask the
reduction. Each active set is a boolean mask of the entries of X which
changed, and their union selects the entries g reads:
    active_X[idxs] = X_prev[idxs] != X[idxs]
    X_prev[idxs] = X[idxs]
    T[out] f= g(where(active_X[idxs] or active_Y[idxs] ..., val2, val1), args...)

A loop-dependent argument is an access X[idxs] or a masked X,
where(c, X[idxs], val1) with the branches in either order, whose condition
reads nothing else the loop defines. A masked X only changes where X does,
so the active set of X masks it too.

The copy to X_prev is plain, so CopyPropagation sees that X_prev holds X,
and MaskCopies then narrows it to the entries active_X marks.

Active sets, and the results of the reductions they mask, take byte map
levels, which only store the entries that changed, so each iteration only
visits those.

The pass runs after LowerFixpointLoops, so it only sees while loops.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from finch.algebra import ffuncs
from finch.symbolic import gensym
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Break,
    PointwiseCall,
    Einsum,
    Function,
    Expression,
    IfElse,
    Literal,
    Node,
    Return,
    While,
)
from ...ir.formats import byte_map_levels, fiber_ftype, with_fill
from ...ir.semirings import IDEMPOTENT_OPS, SEMIRINGS
from ..core_analyze.liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)
from ..core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from ..passes import Pass, GlamPassContext
from ..utils import (
    clone,
    create_like,
    nested_statements,
)

# The ids of the reductions whose results are only folded into an accumulator.
InplaceSemiringReductionStmts = set[int]


def _folded(statement: Node, op: Literal) -> Expression | None:
    """The value e of an update A[out] f= e or A[out] = f(A[out], e) with op
    f, and None for any other statement."""
    match statement:
        case Einsum() if statement.is_store:
            return None
        case Einsum(_, _, _, arg) if statement.is_inplace and statement.op == op:
            return arg
        case Einsum(Literal(overwrite), tns, idxs, PointwiseCall(call_op, (lhs, rhs))) if (
            call_op == op and overwrite is ffuncs.overwrite
        ):
            current = Access(tns, idxs)
            if lhs == current:
                return rhs
            if rhs == current:
                return lhs
    return None


def _direct_reads(statement: Node) -> set[Alias]:
    """The aliases statement reads, without those of nested statements."""
    match statement:
        case While(cond, _) | IfElse(cond, _, _):
            return get_variables_in_expr(cond)
        case _:
            return get_variables_in_stmt(statement)


def _is_fold_of(statement: Node, source: Alias, op: Literal) -> bool:
    """Whether statement folds source into another alias with op."""
    folded = _folded(statement, op)
    return (
        folded is not None
        and statement.tns != source
        and folded == Access(source, statement.idxs)
    )


def _continuing_writes(bodies: tuple[Node, ...], alias: Alias) -> list[Node]:
    """The statements of bodies which write alias, without those of branches
    which end in a return or a break, after which the loop does not go on."""
    if any(isinstance(statement, (Return, Break)) for statement in bodies):
        return []
    writes: list[Node] = []
    for statement in bodies:
        match statement:
            case IfElse(_, if_bodies, else_bodies):
                writes += _continuing_writes(if_bodies, alias)
                writes += _continuing_writes(else_bodies, alias)
            case While(_, loop_bodies):
                writes += [
                    body
                    for body in nested_statements(loop_bodies)
                    if alias in get_definitions_in_stmt(body)
                ]
            case _ if alias in get_definitions_in_stmt(statement):
                writes.append(statement)
    return writes


def _fold(
    bodies: tuple[Node, ...], k: int, program_statements: list[Node]
) -> Einsum | None:
    """The fold of the result of the reduction bodies[k] into an accumulator,
    or None if there is none."""
    statement = bodies[k]
    result = statement.tns
    fold = next(
        (
            body
            for body in bodies[k + 1 :]
            if _is_fold_of(body, result, statement.op)
        ),
        None,
    )
    if fold is None:
        return None
    reads_result = [body for body in program_statements if result in _direct_reads(body)]
    writes_accumulator = _continuing_writes(bodies, fold.tns)
    if _continuing_writes(bodies, result) != [statement] or reads_result != [fold]:
        return None
    if any(_folded(body, statement.op) is None for body in writes_accumulator):
        return None
    return fold


def _find_folded_in_loop_body(
    bodies: tuple[Node, ...],
    program_statements: list[Node],
    inplace_semiring_reduction_stmt: InplaceSemiringReductionStmts,
) -> None:
    for k, statement in enumerate(bodies):
        if (
            isinstance(statement, Einsum)
            and not statement.is_store
            and not statement.is_inplace
            and statement.op.val in IDEMPOTENT_OPS
            and isinstance(statement.arg, PointwiseCall)
            and _fold(bodies, k, program_statements) is not None
        ):
            inplace_semiring_reduction_stmt.add(id(statement))


def _find_folded(
    bodies: tuple[Node, ...],
    program_statements: list[Node],
    inplace_semiring_reduction_stmt: InplaceSemiringReductionStmts,
) -> None:
    for statement in bodies:
        match statement:
            case While(_, loop_bodies):
                _find_folded_in_loop_body(
                    loop_bodies, program_statements, inplace_semiring_reduction_stmt
                )
                _find_folded(
                    loop_bodies, program_statements, inplace_semiring_reduction_stmt
                )
            case IfElse(_, if_bodies, else_bodies):
                _find_folded(
                    if_bodies, program_statements, inplace_semiring_reduction_stmt
                )
                _find_folded(
                    else_bodies, program_statements, inplace_semiring_reduction_stmt
                )


def find_folded_reductions(program: Function) -> InplaceSemiringReductionStmts:
    """The ids of the reductions in the loops of program whose results are
    only folded into an accumulator."""
    inplace_semiring_reduction_stmt: InplaceSemiringReductionStmts = set()
    bodies = program.body.bodies
    _find_folded(bodies, nested_statements(bodies), inplace_semiring_reduction_stmt)
    return inplace_semiring_reduction_stmt



@dataclass
class LoopDependentArg:
    """An argument of a marked statement that is defined in its loop."""

    access: Access
    prev: Alias
    active: Alias


@dataclass
class MarkedStatement:
    """A folded semiring reduction that the pass masks with active sets."""

    val1: Any
    val2: Any
    dependent_args: list[LoopDependentArg]


def _call(op: Any, *args: Expression) -> PointwiseCall:
    return PointwiseCall(Literal(op), args)


def _overwrite(tns: Alias, idxs: tuple, arg: Expression) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), tns, idxs, arg)


def _is_literal(expression: Expression, value: Any) -> bool:
    return isinstance(expression, Literal) and expression.val == value


def _masked_access(
    arg: Expression, zero: Any, loop_dependent: set[Alias]
) -> Access | None:
    """The access X[idxs] when arg is X[idxs] or a masked X, where(c, X[idxs],
    zero) or where(c, zero, X[idxs]), with X the only loop-dependent alias arg
    reads, and None otherwise. A masked X only changes where X does."""
    match arg:
        case Access(tns, _) if tns in loop_dependent:
            return arg
        case PointwiseCall(Literal(op), (_, Access() as lhs, rhs)) if (
            op is ffuncs.where and _is_literal(rhs, zero)
        ):
            access = lhs
        case PointwiseCall(Literal(op), (_, lhs, Access() as rhs)) if (
            op is ffuncs.where and _is_literal(lhs, zero)
        ):
            access = rhs
        case _:
            return None
    if get_variables_in_expr(arg) & loop_dependent != {access.tns}:
        return None
    return access


def _chain(op: Any, args: list[Expression]) -> Expression:
    """The binary op applied left to right over args."""
    result = args[0]
    for arg in args[1:]:
        result = _call(op, result, arg)
    return result


class ActiveSetPass(Pass[Function]):
    """Pass that masks semiring Einsums in loops with active sets."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        self.inplace_semiring_reductions = find_folded_reductions(program)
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
                case Einsum() if (
                    in_loop and id(statement) in self.inplace_semiring_reductions
                ):
                    marked = self._mark(statement)
                    if marked is not None:
                        self.marked[id(statement)] = marked
                case While(_, loop_bodies):
                    self._mark_active_set_eligible_stmt(loop_bodies, in_loop=True)
                case IfElse(_, if_bodies, else_bodies):
                    self._mark_active_set_eligible_stmt(if_bodies, in_loop=False)
                    self._mark_active_set_eligible_stmt(else_bodies, in_loop=False)

    def _mark(self, statement: Einsum) -> MarkedStatement | None:
        """Return how to mask statement, a folded reduction, or None if it is
        left unchanged."""
        semiring = SEMIRINGS.get((statement.op.val, statement.arg.op.val))
        if semiring is None:
            return None
        loop_dependent = self.loop_dependence.get_loop_dependent_args(statement)
        accesses = [
            _masked_access(arg, semiring[0], loop_dependent)
            for arg in statement.arg.args
        ]
        # An argument which reads the loop's data in any other way may change
        # where no active set marks an entry.
        if any(
            access is None and get_variables_in_expr(arg) & loop_dependent
            for arg, access in zip(statement.arg.args, accesses)
        ):
            return None
        dependent_args = [
            LoopDependentArg(
                access,
                Alias(gensym(f"{access.tns.name}_prev")),
                Alias(gensym("active")),
            )
            for access in accesses
            if access is not None
        ]
        if not dependent_args:
            return None
        # The result only holds the contributions of the entries the active
        # sets mark, so it takes their formats too.
        self._set_active_format(statement.tns, self.formats[statement.tns])
        val1, val2 = semiring
        return MarkedStatement(val1, val2, dependent_args)

    def _rewrite(self, bodies: tuple[Node, ...], peeled: bool = False) -> tuple[Node, ...]:
        """Rewrite bodies, copying operands in a peeled iteration and masking otherwise."""
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case While(_, loop_bodies):
                    loop = replace(statement, bodies=self._rewrite(loop_bodies))
                    if any(id(body) in self.marked for body in loop_bodies):
                        # Clone the peeled block so that statements continue to have
                        # unique ids. The peeled iteration runs in a copy of the
                        # loop which breaks after it, so a break in it leaves the
                        # loop.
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
                case Einsum() if id(statement) in self.marked and peeled:
                    marked = self.marked[id(statement)]
                    for arg in marked.dependent_args:
                        statements.extend(self._create(arg.prev, arg.access.tns))
                    statements.extend(
                        _overwrite(arg.prev, arg.access.idxs, arg.access)
                        for arg in marked.dependent_args
                    )
                    for arg in marked.dependent_args:
                        statements.extend(self._create_active_set(arg))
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
        active: bool = False,
    ) -> list[Node]:
        """The creation of tns in the format of source, with fill if given,
        or the format of an active set when active. When source is a scalar,
        so is tns, which needs no creation."""
        fmt = self.formats[source]
        if fill is not None:
            fmt = with_fill(fmt, np.asarray(fill)[()])
        if active:
            fmt = self._set_active_format(tns, fmt)
        else:
            self.formats[tns] = fmt
        if fmt.ndim == 0:
            return []
        return create_like(tns, source, self.formats)

    def _set_active_format(
        self, tns: Alias, fmt: FiberTensorFType
    ) -> FiberTensorFType:
        """Give tns the format of an active set with the fill of fmt, and
        return it. An active set takes byte map levels, which only store the
        entries that changed, so the statements reading it only visit those."""
        if fmt.ndim > 0:
            fmt = fiber_ftype(byte_map_levels(fmt.ndim), fmt.fill_value.value)
        self.formats[tns] = fmt
        return fmt

    def _create_active_set(self, arg: LoopDependentArg) -> list[Node]:
        """The creation of the active set of arg."""
        return self._create(arg.active, arg.access.tns, False, active=True)

    @staticmethod
    def _write_active_set(arg: LoopDependentArg) -> tuple[Einsum, Einsum]:
        """Write the active set of arg, whether each entry changed, then copy
        arg to its prev alias."""
        idxs = arg.access.idxs
        changed = _call(ffuncs.ne, Access(arg.prev, idxs), arg.access)
        return (
            _overwrite(arg.active, idxs, changed),
            _overwrite(arg.prev, idxs, arg.access),
        )

    def _insert_active_set(
        self, statement: Einsum, marked: MarkedStatement
    ) -> list[Node]:
        statements: list[Node] = []
        for arg in marked.dependent_args:
            statements.extend(self._write_active_set(arg))
        statements.append(self._masked_update(statement, marked))
        return statements

    @staticmethod
    def _masked_update(statement: Einsum, marked: MarkedStatement) -> Einsum:
        """The statement reading only the entries the active sets mark: g also
        takes val2 where any active set marks an entry and val1 elsewhere."""
        call = statement.arg
        assert isinstance(call, PointwiseCall)
        active = [Access(arg.active, arg.access.idxs) for arg in marked.dependent_args]
        mask = _call(
            ffuncs.where,
            _chain(ffuncs.logical_or, active),
            Literal(marked.val2),
            Literal(marked.val1),
        )
        return replace(statement, arg=PointwiseCall(call.op, (mask, *call.args)))
