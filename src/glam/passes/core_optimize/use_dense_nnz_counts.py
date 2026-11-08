"""Read the positions a registered dense tensor stores as its nnz.

A dense level stores every position, so stored(X, level) of a dense X is its
extent. For a tensor in the DenseNnzRegistry, whose kernels count its entries
which are not fill, each count

    c = stored(X, level)

becomes

    c = nnz(X, level)

which reads the innermost level as the entries of X which are not fill per
position above it, and any other level as stored does. The product of the
counts of every level is then the nnz of X. The pass runs once the counts the
passes read are final, so it covers the costs of push-pull, the estimates of
format swapping and the reads of SpecializeCountEinsums alike.
"""

from __future__ import annotations

from dataclasses import replace

from ...ir.core_nodes import (
    Body,
    CustomConstructor,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)
from ..passes import GlamPassContext, Pass


class UseDenseNnzCounts(Pass[Function]):
    """Pass that reads the counts of registered dense tensors from their
    nnz."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.registry = context.dense_nnz
        if not self.registry:
            return program
        bodies = self._rewrite(program.body.bodies)
        if bodies == program.body.bodies:
            return program
        program = replace(program, body=Body(bodies))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        return tuple(self._statement(statement) for statement in bodies)

    def _statement(self, statement: Node) -> Node:
        match statement:
            case While(_, bodies) | FixpointLoop(_, bodies):
                return replace(statement, bodies=self._rewrite(bodies))
            case IfElse(_, if_bodies, else_bodies):
                return replace(
                    statement,
                    if_bodies=self._rewrite(if_bodies),
                    else_bodies=self._rewrite(else_bodies),
                )
            case CustomConstructor(_, Literal("stored"), (tns, *_)) if (
                tns in self.registry
            ):
                return replace(statement, name=Literal("nnz"))
        return statement
