"""Symbolic shape inference over the aliases of a function.

Shapes are GLAM expressions evaluated at runtime, such as n[] for a tensor
built by full(n[], v), so they hold for every call that shares a compiled
program.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...ir.glam_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)
from ...ir.glam_op import arange, full
from ..passes import Pass, PassContext

# The size of each dimension of a tensor, or None when its rank is unknown.
Shape = tuple[Expression | None, ...] | None


def get_einsums(bodies: tuple[Node, ...]) -> list[Einsum]:
    """Return every Einsum in bodies, including those nested in control flow."""
    statements: list[Einsum] = []
    for statement in bodies:
        match statement:
            case Einsum():
                statements.append(statement)
            case While(_, loop_bodies):
                statements.extend(get_einsums(loop_bodies))
            case IfElse(_, if_bodies, else_bodies):
                statements.extend(get_einsums(if_bodies))
                statements.extend(get_einsums(else_bodies))
    return statements


@dataclass
class ShapeInfo:
    """Symbolic shapes of the aliases of a function."""

    shapes: dict[Alias, Shape]

    def get_shape(self, alias: Alias) -> Shape:
        return self.shapes.get(alias)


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


def compute_shapes(function: Function) -> ShapeInfo:
    """Infer the shape of every alias, ignoring control flow.

    A tensor is assumed to keep its shape across definitions, so each
    dimension takes the first size found for it.
    """
    shapes: dict[Alias, Shape] = {}
    einsums = get_einsums(function.body.bodies)
    changed = True
    while changed:
        changed = False
        for einsum in einsums:
            shape = _einsum_shape(einsum, shapes)
            if shape is None:
                continue
            known = shapes.get(einsum.tns)
            merged = (
                shape
                if known is None or len(known) != len(shape)
                else tuple(
                    old if old is not None else new
                    for old, new in zip(known, shape, strict=True)
                )
            )
            if merged != known:
                shapes[einsum.tns] = merged
                changed = True
    return ShapeInfo(shapes)


class ShapeAnalysisPass(Pass[Function]):
    """Pass that records the symbolic shapes of a function's aliases."""

    def run(self, program: Function, context: PassContext) -> Function:
        context.set_result(self, compute_shapes(program))
        return program
