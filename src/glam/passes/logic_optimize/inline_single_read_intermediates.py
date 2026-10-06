"""Inline intermediates that a plan defines and reads exactly once.

This is like Finch's ``propagate_copy_queries``, but for any query, not just
copies. A plan such as

    D_mask[j] = Aggregate(min, inf, ..., i)
    D[j] = MapJoin(min, Table(D, j), Table(D_mask, j))

becomes

    D[j] = MapJoin(min, Table(D, j), Aggregate(min, inf, ..., i))

so the intermediary ``D_mask`` is never materialized.
"""

from __future__ import annotations

from typing import cast

from finch.symbolic import Fixpoint, PostOrderDFS, PostWalk, Rewrite

from ...ir.logic_nodes import Field, Function, LogicExpression, Plan, Query, Table
from ..passes import Pass, PassContext
from .utils import map_plans


def _inlinable(plan: Plan) -> dict[Table, LogicExpression]:
    """Map the table each inlinable definition of ``plan`` defines to the
    expression it is defined as."""
    bodies = plan.bodies
    readers: dict[Table, tuple[LogicExpression, int]] = {}
    for k, body in enumerate(bodies):
        if not isinstance(body, Query):
            continue
        tbl, rhs = body.lhs, body.rhs
        alias, idxs = tbl.tns, tbl.idxs

        # Avoid inlining broadcasts
        if set(rhs.fields()) != set(idxs):
            continue

        # The alias must appear only here and in one later query, which reads
        # it in the same order. Any other appearance redefines it, reads an
        # earlier value, or produces it from the plan.
        uses = [m for m, b in enumerate(bodies) for n in PostOrderDFS(b) if n == alias]
        match uses:
            case [first, m] if first == k < m and isinstance(bodies[m], Query):
                reader = bodies[m]
            case _:
                continue
        if tbl not in PostOrderDFS(reader.rhs):
            continue

        # Nothing between the definition and the read may overwrite what the
        # definition reads, and the fields the definition reduces over must
        # not capture fields of the reader.
        reads = {n.tns for n in PostOrderDFS(rhs) if isinstance(n, Table)}
        if any(b.lhs.tns in reads for b in bodies[k + 1 : m] if isinstance(b, Query)):
            continue
        local = {n for n in PostOrderDFS(rhs) if isinstance(n, Field)} - set(idxs)
        if any(n in local for n in PostOrderDFS(reader)):
            continue

        readers[tbl] = (rhs, m)

    # A definition read by another definition being inlined waits for the next
    # round, since its reader is removed rather than rewritten.
    return {
        tbl: rhs for tbl, (rhs, m) in readers.items() if bodies[m].lhs not in readers
    }


def _inline(plan: Plan) -> Plan | None:
    inline = _inlinable(plan)
    if not inline:
        return None
    kept = tuple(
        body
        for body in plan.bodies
        if not (isinstance(body, Query) and body.lhs in inline)
    )

    def substitute(node):
        if isinstance(node, Table):
            return inline.get(node)
        return None

    return Rewrite(PostWalk(substitute))(Plan(kept))


def inline_single_read_intermediates(plan: Plan) -> Plan:
    """Inline, until none remain, the intermediates ``plan`` reads once."""
    return Rewrite(Fixpoint(_inline))(plan)


class InlineSingleReadIntermediatesPass(Pass[Function]):
    def run(self, program: Function, context: PassContext) -> Function:
        return cast(Function, map_plans(program, inline_single_read_intermediates))
