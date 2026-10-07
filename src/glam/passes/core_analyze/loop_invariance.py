"""Label each Einsum inside a loop as invariant or not in its innermost loop.

An Einsum X[idxs] = rhs is invariant in loop L when it is the only definition
of X in L and every alias rhs reads is either never defined in L, or defined
by a single invariant Einsum of L that dominates it.
"""

from __future__ import annotations

from dataclasses import replace

from ...ir.glam_nodes import Alias, Body, Einsum, Function, IfElse, Node, While
from ..passes import Pass, PassContext
from .liveness_analysis import get_definitions_in_stmt, get_variables_in_stmt
from .loop_info import Loop, LoopInfo, LoopAnalysisPass, compute_dominators

LOOP_INVARIANT = "loop_invariant"


def compute_loop_invariance(loop_info: LoopInfo) -> dict[int, bool]:
    """Map the id of each Einsum inside a loop to its invariance in that loop."""
    dominators = compute_dominators(loop_info.cfg)
    # Position of each statement, used to decide dominance within a block.
    positions: dict[int, tuple[str, int]] = {
        id(statement): (block.id, index)
        for block in loop_info.cfg.blocks.values()
        for index, statement in enumerate(block.statements)
    }

    def dominates(first: Node, second: Node) -> bool:
        first_block, first_index = positions[id(first)]
        second_block, second_index = positions[id(second)]
        if first_block == second_block:
            return first_index < second_index
        return first_block in dominators.get(second_block, set())

    invariance: dict[int, bool] = {}
    for loop in loop_info.loops:
        invariance.update(_loop_invariance(loop, loop_info, dominates))
    return invariance


def _loop_invariance(loop: Loop, loop_info: LoopInfo, dominates) -> dict[int, bool]:
    # Definitions anywhere in the loop, including its subloops.
    definitions: dict[Alias, list[Einsum]] = {}
    for block in loop.blocks:
        for statement in block.statements:
            for alias in get_definitions_in_stmt(statement):
                definitions.setdefault(alias, []).append(statement)

    candidates = [
        statement
        for block in loop.blocks
        if loop_info.get_loop_for(block) is loop
        for statement in block.statements
        if isinstance(statement, Einsum) and len(definitions[statement.tns]) == 1
    ]

    # Optimistically assume every candidate is invariant and drop those that
    # read a variant value until nothing changes.
    invariant = {id(statement) for statement in candidates}

    def reads_invariant(statement: Einsum, alias: Alias) -> bool:
        defs = definitions.get(alias, [])
        if not defs:
            return True
        return (
            len(defs) == 1
            and id(defs[0]) in invariant
            and dominates(defs[0], statement)
        )

    changed = True
    while changed:
        changed = False
        for statement in candidates:
            if id(statement) in invariant and not all(
                reads_invariant(statement, alias)
                for alias in get_variables_in_stmt(statement)
            ):
                invariant.discard(id(statement))
                changed = True

    return {
        id(statement): id(statement) in invariant
        for block in loop.blocks
        if loop_info.get_loop_for(block) is loop
        for statement in block.statements
        if isinstance(statement, Einsum)
    }


class LoopInvarianceAnalysisPass(Pass[Function]):
    """Pass that sets the loop_invariant metadata on Einsums inside loops."""

    def run(self, program: Function, context: PassContext) -> Function:
        invariance = compute_loop_invariance(context.get_result(LoopAnalysisPass))

        def label(node: Node) -> Node:
            match node:
                case Einsum() if id(node) in invariance:
                    metadata = dict(node.metadata)
                    metadata[LOOP_INVARIANT] = invariance[id(node)]
                    return replace(node, metadata=tuple(metadata.items()))
                case Body(bodies):
                    return replace(node, bodies=tuple(map(label, bodies)))
                case While(_, bodies):
                    return replace(node, bodies=tuple(map(label, bodies)))
                case IfElse(_, if_bodies, else_bodies):
                    return replace(
                        node,
                        if_bodies=tuple(map(label, if_bodies)),
                        else_bodies=tuple(map(label, else_bodies)),
                    )
                case _:
                    return node

        return replace(program, body=label(program.body))
