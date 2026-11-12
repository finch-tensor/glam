"""Lower each transpose to the transpose the caller provided, if any, and
otherwise to a copy, e.g.

    P = transpose(G, 1, 0)

becomes

    found = has_transpose(G, 1, 0)
    if found[]
        P = transpose(G, 1, 0)
    else
        n1 = size(G, 1)
        n0 = size(G, 0)
        P = Tensor(n1[], n0[])
        P[i1, i0] = G[i0, i1]
    end

where the transpose in the if branch only looks up the provided one. The
copy may write P against its storage order, which the notation lowerer
stages through a temp. A transpose of a tensor push_pull_transposes names
is always provided, so it is only looked up. The pass runs after the
optimizations, so that they move and deduplicate each transpose as one
statement.
"""

from __future__ import annotations

from dataclasses import replace

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    Index,
    Literal,
    Node,
    While,
    FunctionCall,
    TENSOR,
)
from ..core_analyze.push_pull_analysis import PUSH_PULL_TRANSPOSES
from ..core_analyze.verify_custom_constructors import HAS_TRANSPOSE_FORMAT
from ..passes import GlamPassContext, Pass
from ..utils import define_extent, transpose_perm


class LowerTransposes(Pass[Function]):
    """Pass that lowers each transpose to a lookup of a provided transpose,
    falling back to a copy."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.formats = context.formats
        self.provided = frozenset(context.metadata.get(PUSH_PULL_TRANSPOSES, ()))
        program = replace(program, body=Body(self._rewrite(program.body.bodies)))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case FunctionCall(_, Literal("transpose"), _):
                    statements.extend(self._lower(statement))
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
                    statements.append(statement)
        return tuple(statements)

    def _lower(self, transpose: FunctionCall) -> list[Node]:
        if transpose.args[0].name in self.provided:
            return [transpose]
        found = Alias(gensym(f"{transpose.tns.name}_found"))
        self.formats[found] = HAS_TRANSPOSE_FORMAT
        lookup = FunctionCall(found, Literal("has_transpose"), transpose.args)
        return [lookup, IfElse(Access(found, ()), (transpose,), self._copy(transpose))]

    def _copy(self, transpose: FunctionCall) -> tuple[Node, ...]:
        """The creation of the tensor transpose writes, and the copy of its
        source into it."""
        source = transpose.args[0]
        perm = transpose_perm(transpose)
        statements: list[Node] = []
        extents: list[Access] = []
        for axis in perm:
            definition, extent = define_extent(source, axis, self.formats)
            statements.append(definition)
            extents.append(extent)
        idxs = tuple(Index(f"{source.name}_i{k}") for k in range(len(perm)))
        copy = Einsum(
            Literal(ffuncs.overwrite),
            transpose.tns,
            tuple(idxs[axis] for axis in perm),
            Access(source, idxs),
        )
        create = FunctionCall(transpose.tns, Literal(TENSOR), tuple(extents))
        return (*statements, create, copy)
