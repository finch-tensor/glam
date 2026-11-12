"""Remove the masks which only duplicate a boolean tensor, and read the
tensor instead, e.g. the mask ActiveSetPass makes of the entries G stores in

    G_nonfill[i, j] = G[i, j] != 0
    while cond
        active_result[j] or= active[i] and G_nonfill[i, j]
        ...
    end

When G is boolean, G[i, j] != 0 is G[i, j], so G_nonfill is a copy of G,
which costs a copy of G per call and a second edge array to stream in every
iteration. Reading G instead also lets InsertPushPullTraversal pull the mark
through a transpose of G, which a mask it was never given a transpose of
cannot be.

A statement S, M[idxs] = e, in a body duplicates X when

    1. e is X[idxs], or a comparison of it which is the identity on booleans,
       X[idxs] != false and X[idxs] == true (with 0 and 1 for false and true),
       and X is boolean, with idxs distinct,
    2. M has the format of X and no alternate formats,
    3. S is the only statement of the function besides creations of M which
       writes M, and no statement but a creation writes X, so M holds X from
       S on, and M is not an argument of the function,
    4. every read of M is a statement after S in the same body, or nested in
       one, so S has run whenever M is read, and no creation of M follows S
       there.

The pass then reads X in place of M and removes S. The creation of M is left
for DeadCodeEliminationPass.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np
from finch.algebra import ffuncs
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
)
from ..core_analyze.liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)
from ..passes import GlamPassContext, Pass
from ..utils import nested_statements, rename, rename_reads


def _is_bool(access: Access, formats: Mapping[Alias, FiberTensorFType]) -> bool:
    fmt = formats.get(access.tns)
    return fmt is not None and isinstance(fmt.fill_value.value, (bool, np.bool_))


def _is_number(value: Any, number: int) -> bool:
    return isinstance(value, (bool, int, float, np.bool_, np.number)) and value == number


def as_copy(
    expression: Expression, formats: Mapping[Alias, FiberTensorFType]
) -> Access | None:
    """The access expression equals, when it is an access or a comparison of a
    boolean access which is the identity, else None."""
    match expression:
        case Access():
            return expression
        case PointwiseCall(Literal(op), (Access() as access, Literal(value))) | PointwiseCall(
            Literal(op), (Literal(value), Access() as access)
        ) if _is_bool(access, formats) and (
            (op is ffuncs.ne and _is_number(value, 0))
            or (op is ffuncs.eq and _is_number(value, 1))
        ):
            return access
    return None


def _direct_reads(statement: Node) -> set[Alias]:
    """The aliases statement reads, without those of nested statements."""
    match statement:
        case While(cond, _) | IfElse(cond, _, _):
            return get_variables_in_expr(cond)
        case FixpointLoop(tnss, _):
            return set(tnss)
        case _:
            return get_variables_in_stmt(statement)


def _reads(bodies: tuple[Node, ...]) -> Counter[Alias]:
    """How many statements of bodies, nested ones included, read each alias."""
    return Counter(
        alias for statement in nested_statements(bodies) for alias in _direct_reads(statement)
    )


def _writes(bodies: tuple[Node, ...], allocations: bool = False) -> Counter[Alias]:
    """How many statements of bodies, nested ones included, write each alias:
    its allocations when allocations is set, else the other statements."""
    return Counter(
        alias
        for statement in nested_statements(bodies)
        if not isinstance(statement, (While, IfElse, FixpointLoop))
        and (isinstance(statement, FunctionCall) and statement.is_allocation)
        == allocations
        for alias in get_definitions_in_stmt(statement)
    )


class DuplicateMaskElimination(Pass[Function]):
    """Pass that reads a boolean tensor in place of each mask copying it."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.formats = context.formats
        self.alternates = context.alternate_formats
        self.args = set(program.args)
        bodies = program.body.bodies
        self.writes = _writes(bodies)
        self.reads = _reads(bodies)
        self.duplicates: dict[Alias, Alias] = {}
        self._find(bodies)
        if not self.duplicates:
            return program
        # A duplicate of a duplicate reads the original tensor.
        for mask, source in self.duplicates.items():
            while source in self.duplicates:
                source = self.duplicates[source]
            self.duplicates[mask] = source
        program = Function(
            program.name, program.args, Body(self._rewrite(bodies))
        )
        context.rebuild_cfg(program)
        return program

    def _source(self, statement: Node) -> Alias | None:
        """The tensor statement copies, when it is a duplicate mask."""
        if not (
            isinstance(statement, Einsum)
            and statement.op.val is ffuncs.overwrite
            and not statement.is_store
        ):
            return None
        mask, idxs = statement.tns, statement.idxs
        access = as_copy(statement.arg, self.formats)
        if (
            access is None
            or access.idxs != idxs
            or len(set(idxs)) != len(idxs)
            or access.tns == mask
        ):
            return None
        source = access.tns
        if (
            mask in self.args
            or mask in self.alternates
            or self.formats.get(mask) != self.formats.get(source)
            or self.writes[mask] != 1
            or self.writes[source] != 0
        ):
            return None
        return source

    def _find(self, bodies: tuple[Node, ...]) -> None:
        for k, statement in enumerate(bodies):
            source = self._source(statement)
            # Every read of the mask must follow it in this body, and no
            # creation of the mask may reset it after it.
            after = bodies[k + 1 :]
            if (
                source is not None
                and _reads(after)[statement.tns] == self.reads[statement.tns]
                and _writes(after, allocations=True)[statement.tns] == 0
            ):
                self.duplicates[statement.tns] = source
            match statement:
                case While(_, nested) | FixpointLoop(_, nested):
                    self._find(nested)
                case IfElse(_, if_bodies, else_bodies):
                    self._find(if_bodies)
                    self._find(else_bodies)

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        rewritten: list[Node] = []
        for statement in bodies:
            if (
                isinstance(statement, Einsum)
                and not statement.is_store
                and statement.tns in self.duplicates
            ):
                continue
            renames = self.duplicates
            match statement:
                case While(cond, nested):
                    statement = While(rename(cond, renames), self._rewrite(nested))
                case FixpointLoop(tnss, nested):
                    tnss = tuple(dict.fromkeys(renames.get(tns, tns) for tns in tnss))
                    statement = FixpointLoop(tnss, self._rewrite(nested))
                case IfElse(cond, if_bodies, else_bodies):
                    statement = IfElse(
                        rename(cond, renames),
                        self._rewrite(if_bodies),
                        self._rewrite(else_bodies),
                    )
                case _:
                    statement = rename_reads(statement, renames)
            rewritten.append(statement)
        return tuple(rewritten)
