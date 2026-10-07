"""Mask semiring Einsums in loops with the active sets of their operands.

A statement A[out] f= g(args...) inside a loop, where f and g form a semiring
<f, g, val1, val2>, only needs to recompute the outputs reached from operand
entries that changed since the statement last ran. For every argument X[idxs]
defined in the loop, the pass keeps a copy X_prev and rewrites the statement to

    active[idxs] = where(X_prev[idxs] != X[idxs], val2, val1)
    X_prev[idxs] = X[idxs]
    active_result[out] f= g(args with each X replaced by its active set)
    A_new[out] f= g(where(active_result[out] != val1, val2, val1), args...)
    A[out] = where(active_result[out] != val1, A_new[out], A[out])

with X_prev[idxs] = full(<shape of X>, <fill of X>) inserted before the loop.
val1 is the identity of f and the annihilator of g, and val2 the identity of g.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from finch.algebra import StaticFill, ffuncs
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
from ...ir.glam_op import EagerGlamOp, arange, full
from ..core_analyze.liveness_analysis import get_definitions_in_stmt
from ..core_analyze.loop_analysis import LoopInfo, LoopAnalysisPass
from ..logic_analyze.fill_analysis import UnknownFill
from ..passes import Pass, PassContext

# (f, g) -> (val1, val2): identity of f / annihilator of g, identity of g.
SEMIRINGS: dict[tuple[Any, Any], tuple[Any, Any]] = {
    (ffuncs.add, ffuncs.mul): (0, 1),
    (ffuncs.min, ffuncs.add): (math.inf, 0),
}

# A fill that differs between definitions or runs with the same ftypes.
_DYNAMIC = object()

# The size of each dimension of a tensor, or None when its rank is unknown.
Shape = tuple[Expression | None, ...] | None


def _same_fill(left: Any, right: Any) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) and math.isnan(right):
            return True
    return bool(left == right)


@dataclass
class ShapesAndFills:
    """Symbolic shapes and static fills of the aliases of a function.

    Shapes are GLAM expressions evaluated at runtime, such as n[] for a tensor
    built by full(n[], v), and fills only come from static fills of the
    argument ftypes, so both hold for every call that shares a compiled
    program.
    """

    shapes: dict[Alias, Shape]
    # A missing alias has no fill inferred yet, and _DYNAMIC has no static fill.
    fills: dict[Alias, Any]

    def get_shape(self, alias: Alias) -> Shape:
        return self.shapes.get(alias)

    def get_fill(self, alias: Alias) -> Any:
        """Return the static fill of alias, or _DYNAMIC if it has none."""
        return self.fills.get(alias, _DYNAMIC)


def _einsums(bodies: tuple[Node, ...]) -> list[Einsum]:
    statements: list[Einsum] = []
    for statement in bodies:
        match statement:
            case Einsum():
                statements.append(statement)
            case While(_, loop_bodies):
                statements.extend(_einsums(loop_bodies))
            case IfElse(_, if_bodies, else_bodies):
                statements.extend(_einsums(if_bodies))
                statements.extend(_einsums(else_bodies))
    return statements


def _expression_fill(expression: Expression, fills: dict[Alias, Any]) -> Any:
    """Return the fill of expression, None if an operand has none inferred yet."""
    match expression:
        case Literal(value):
            return value
        case Access(tns, _):
            return fills.get(tns)
        case Call(Literal(op), args):
            arg_fills = [_expression_fill(arg, fills) for arg in args]
            if any(fill is None for fill in arg_fills):
                return None
            if isinstance(op, EagerGlamOp):
                # Eager ops may ignore some operands, such as the size of full,
                # so operands without a static fill are passed as unknown.
                fill = op.infer_fill_value_from_args(
                    tuple(
                        UnknownFill() if fill is _DYNAMIC else StaticFill(fill)
                        for fill in arg_fills
                    )
                )
                return fill.value if isinstance(fill, StaticFill) else _DYNAMIC
            if any(fill is _DYNAMIC for fill in arg_fills):
                return _DYNAMIC
            return op(*arg_fills)
        case _:
            return _DYNAMIC


def _einsum_fill(einsum: Einsum, fills: dict[Alias, Any]) -> Any:
    fill = _expression_fill(einsum.arg, fills)
    if fill is None or fill is _DYNAMIC:
        return fill
    reduces = bool(einsum.arg.get_idxs() - set(einsum.idxs))
    # Reducing a fill over a dimension keeps it only when f is idempotent on it.
    if reduces and not _same_fill(einsum.op.val(fill, fill), fill):
        return _DYNAMIC
    return fill


def _einsum_shape(einsum: Einsum, shapes: dict[Alias, Shape]) -> Shape:
    match einsum.arg:
        case Call(Literal(op), (size, *_)) if op is full or op is arange:
            return (size,) if len(einsum.idxs) == 1 else None

    accesses: list[Access] = []

    def collect(expression: Expression) -> None:
        match expression:
            case Access():
                accesses.append(expression)
            case Call(_, args):
                for arg in args:
                    collect(arg)

    collect(einsum.arg)
    sizes: list[Expression | None] = []
    for index in einsum.idxs:
        size = None
        for access in accesses:
            shape = shapes.get(access.tns)
            if shape is None:
                continue
            for position, access_index in enumerate(access.idxs):
                if access_index == index and shape[position] is not None:
                    size = shape[position]
                    break
            if size is not None:
                break
        sizes.append(size)
    return tuple(sizes)


def compute_shapes_and_fills(
    function: Function, args: tuple[Any, ...]
) -> ShapesAndFills:
    """Infer the shape and fill of every alias, ignoring control flow.

    A tensor is assumed to keep its shape across definitions, so each
    dimension takes the first size found for it. A fill is static only when
    every definition of the alias agrees on it.
    """
    shapes: dict[Alias, Shape] = {}
    fills: dict[Alias, Any] = {}
    for alias, tensor in zip(function.args, args, strict=True):
        fill = tensor.ftype.fill_value
        fills[alias] = fill.value if isinstance(fill, StaticFill) else _DYNAMIC

    einsums = _einsums(function.body.bodies)
    changed = True
    while changed:
        changed = False
        for einsum in einsums:
            alias = einsum.tns
            shape = _einsum_shape(einsum, shapes)
            known = shapes.get(alias)
            if shape is not None:
                merged = (
                    shape
                    if known is None or len(known) != len(shape)
                    else tuple(
                        old if old is not None else new
                        for old, new in zip(known, shape, strict=True)
                    )
                )
                if merged != known:
                    shapes[alias] = merged
                    changed = True

            fill = _einsum_fill(einsum, fills)
            if fill is None:
                continue
            known_fill = fills.get(alias)
            if known_fill is None:
                merged_fill = fill
            elif known_fill is _DYNAMIC or fill is _DYNAMIC:
                merged_fill = _DYNAMIC
            elif _same_fill(known_fill, fill):
                merged_fill = known_fill
            else:
                merged_fill = _DYNAMIC
            if merged_fill is not known_fill:
                fills[alias] = merged_fill
                changed = True

    return ShapesAndFills(shapes, fills)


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


def _mark(
    statement: Einsum,
    loop_info: LoopInfo,
    function: Function,
    shapes_and_fills: ShapesAndFills,
) -> MarkedStatement | None:
    """Return how to mask statement, or None if it is left unchanged."""
    if not isinstance(statement.arg, Call):
        return None
    semiring = SEMIRINGS.get((statement.op.val, statement.arg.op.val))
    loop = loop_info.get_loop_for_stmt(statement)
    if semiring is None or loop is None:
        return None

    defined_in_loop: set[Alias] = set()
    defined_outside_loop: set[Alias] = set(function.args)
    for block in loop_info.cfg.blocks.values():
        defined = defined_in_loop if loop.contains(block) else defined_outside_loop
        for body in block.statements:
            defined.update(get_definitions_in_stmt(body))
    # The merge reads A, so it must be defined before the first iteration.
    if statement.tns not in defined_outside_loop:
        return None

    dependent_args: list[LoopDependentArg] = []
    for position, arg in enumerate(statement.arg.args):
        if not isinstance(arg, Access) or arg.tns not in defined_in_loop:
            continue
        shape = shapes_and_fills.get_shape(arg.tns)
        fill = shapes_and_fills.get_fill(arg.tns)
        # full takes a single size, so only scalars and vectors are copied.
        if (
            shape is None
            or len(shape) > 1
            or len(shape) != len(arg.idxs)
            or any(size is None for size in shape)
            or fill is _DYNAMIC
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
        loop_info = context.get_result(LoopAnalysisPass)
        shapes_and_fills = compute_shapes_and_fills(program, context.args)
        self.marked: dict[int, MarkedStatement] = {}
        for statement in _einsums(program.body.bodies):
            marked = _mark(statement, loop_info, program, shapes_and_fills)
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
