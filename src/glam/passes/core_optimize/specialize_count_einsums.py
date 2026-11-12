"""Read whether a sparse tensor holds any entry from the positions it stores.

A statement c[] or= X[i, ...], which reduces each entry of a boolean X, is
true when X holds an entry which is not its fill, false. When X is of
SparseByteMap levels and never stores its fill, that is when X stores any
position, which its levels record, so the statement becomes

    X_stored = stored(X, ndim - 1)
    c[] = X_stored[] > 0.0

rather than a loop over X. A byte map stores each position written, even
with its fill, so X never stores its fill when

    1. X is not an argument of the function, and
    2. each statement writing X is a creation, a store of a literal
       other than the fill, or an Einsum whose op, as it is lowered, has the
       fill as its identity, so that NotationLowerer skips writes of the fill.

A boolean X filled with false in the DenseNnzRegistry holds an entry when its
count is positive, so it is read alike, and UseDenseNnzCounts then reads the
count as its nnz.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from finch.algebra import ffuncs, ftype, is_dynamic, is_identity
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Node,
    While,
    FunctionCall,
)
from ...ir.formats import level_names
from ..core_analyze.liveness_analysis import get_definitions_in_stmt
from ..passes import GlamPassContext, Pass
from ..utils import get_op_from_einsum, masked_write, nested_statements, reduction_init
from .semiring_cost import call, stored_count


def _counted(statement: Node) -> Alias | None:
    """The tensor X of a statement c[] or= X[i, ...] over distinct indices
    covering X, and None for any other statement."""
    match statement:
        case Einsum(Literal(op), _, (), Access(tns, idxs)) if (
            op is ffuncs.logical_or and idxs and len(set(idxs)) == len(idxs)
        ):
            return tns
    return None


def _is_false_filled_boolean(fmt: object) -> bool:
    """Whether fmt holds booleans filled with false."""
    if not isinstance(fmt, FiberTensorFType) or is_dynamic(fmt.fill_value):
        return False
    fill = fmt.fill_value.value
    return isinstance(fill, (bool, np.bool_)) and not fill


def _is_boolean_byte_map(fmt: object) -> bool:
    """Whether fmt is of SparseByteMap levels holding booleans filled with
    false."""
    return _is_false_filled_boolean(fmt) and all(
        name == "SparseByteMap" for name in level_names(fmt)
    )


class SpecializeCountEinsums(Pass[Function]):
    """Pass that reads whether a sparse tensor holds any entry from the
    positions it stores."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.formats = context.formats
        self.dense_nnz = context.dense_nnz
        self.args = set(program.args)
        self.statements = nested_statements(program.body.bodies)
        self.sieved: dict[Alias, bool] = {}
        bodies = self._rewrite(program.body.bodies)
        if bodies == program.body.bodies:
            return program
        program = replace(program, body=Body(bodies))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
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
                    statements.extend(self._specialize(statement))
        return tuple(statements)

    def _specialize(self, statement: Node) -> tuple[Node, ...]:
        """statement, or the read of the positions its tensor stores when it
        is a c[] or= X[i, ...] which they decide."""
        tns = _counted(statement)
        if (
            tns is None
            or not self._stores_entries(tns)
            or len(statement.arg.idxs) != self.formats[tns].ndim
        ):
            return (statement,)
        constructor, count = stored_count(tns, self.formats[tns].ndim - 1, self.formats)
        nonempty = call(ffuncs.gt, count, Literal(0.0))
        return (
            constructor,
            Einsum(Literal(ffuncs.overwrite), statement.tns, (), nonempty),
        )

    def _stores_entries(self, tns: Alias) -> bool:
        """Whether tns is a boolean byte map which stores only entries other
        than its fill, or a registered boolean whose count reads them."""
        if tns in self.dense_nnz:
            return _is_false_filled_boolean(self.formats.get(tns))
        if tns not in self.sieved:
            self.sieved[tns] = (
                _is_boolean_byte_map(self.formats.get(tns))
                and tns not in self.args
                and all(
                    self._skips_fill(s)
                    for s in self.statements
                    if tns in get_definitions_in_stmt(s)
                )
            )
        return self.sieved[tns]

    def _skips_fill(self, statement: Node) -> bool:
        """Whether statement writes no entry of the fill of its tensor."""
        match statement:
            case FunctionCall() if statement.is_allocation:
                return True
            case Einsum(_, tns, _, Literal(val)) if statement.is_store:
                return val != self.formats[tns].fill_value.value
            case Einsum() if statement.is_store:
                return False
            case Einsum() if masked_write(statement) is None:
                fill = self.formats[statement.tns].fill_value.value
                op = get_op_from_einsum(
                    statement, reduction_init(statement, self.formats), self.formats
                )
                return is_identity(ftype(op), fill)
        return False
