"""Natural loop detection over the CFG, modeled on LLVM's LoopInfo.

A back edge is an edge latch -> header where the header dominates the latch.
Every back edge into a header contributes to that header's natural loop.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ...ir.glam_nodes import Function, Node
from ..cfg_builder import glam_build_cfg
from ..passes import Pass, PassContext


def reverse_post_order(cfg: ControlFlowGraph) -> list[BasicBlock]:
    """Return the blocks reachable from the entry in reverse post-order."""
    visited: set[str] = set()
    post_order: list[BasicBlock] = []
    stack: list[tuple[BasicBlock, int]] = [(cfg.entry_block, 0)]
    visited.add(cfg.entry_block.id)
    while stack:
        block, next_successor = stack.pop()
        if next_successor < len(block.successors):
            stack.append((block, next_successor + 1))
            successor = block.successors[next_successor]
            if successor.id not in visited:
                visited.add(successor.id)
                stack.append((successor, 0))
        else:
            post_order.append(block)
    return post_order[::-1]


def compute_dominators(cfg: ControlFlowGraph) -> dict[str, set[str]]:
    """Map each reachable block id to the ids of the blocks that dominate it."""
    order = reverse_post_order(cfg)
    reachable = {block.id for block in order}
    dominators = {block.id: set(reachable) for block in order}
    dominators[cfg.entry_block.id] = {cfg.entry_block.id}

    changed = True
    while changed:
        changed = False
        for block in order[1:]:
            predecessors = [
                dominators[pred.id] for pred in block.predecessors if pred.id in reachable
            ]
            new_dominators = set.intersection(*predecessors) | {block.id}
            if new_dominators != dominators[block.id]:
                dominators[block.id] = new_dominators
                changed = True
    return dominators


@dataclass(eq=False)
class Loop:
    """A natural loop identified by its header block."""

    header: BasicBlock
    blocks: list[BasicBlock]

    def contains(self, block: BasicBlock) -> bool:
        return any(member is block for member in self.blocks)

    def __repr__(self) -> str:
        blocks = ", ".join(block.id for block in self.blocks)
        return f"Loop(header={self.header.id}, blocks=[{blocks}])"


@dataclass
class LoopInfo:
    """Natural loops of a CFG, with a lookup from statements to loops."""

    cfg: ControlFlowGraph
    loops: list[Loop]
    _stmt_loops: dict[int, Loop]

    def get_loop_for_stmt(self, statement: Node) -> Loop | None:
        """Return the innermost loop containing statement."""
        return self._stmt_loops.get(id(statement))


def _natural_loop_blocks(
    cfg: ControlFlowGraph,
    header: BasicBlock,
    latches: list[BasicBlock],
    reachable: Collection[str],
) -> list[BasicBlock]:
    """Return the header plus every reachable block that reaches a latch without the header."""
    members = {header.id}
    work_list = [latch for latch in latches if latch.id not in members]
    while work_list:
        block = work_list.pop()
        if block.id in members or block.id not in reachable:
            continue
        members.add(block.id)
        work_list.extend(block.predecessors)
    return [block for block in cfg.blocks.values() if block.id in members]


def compute_loop_info(cfg: ControlFlowGraph) -> LoopInfo:
    """Find the natural loops of cfg."""
    dominators = compute_dominators(cfg)

    back_edges: dict[str, list[BasicBlock]] = {}
    headers: dict[str, BasicBlock] = {}
    for block in reverse_post_order(cfg):
        for successor in block.successors:
            if successor.id in dominators[block.id]:
                headers[successor.id] = successor
                back_edges.setdefault(successor.id, []).append(block)

    loops = [
        Loop(
            header,
            _natural_loop_blocks(cfg, header, back_edges[header_id], dominators.keys()),
        )
        for header_id, header in headers.items()
    ]

    # Natural loops are either nested or disjoint, so visiting them from
    # smallest to largest maps each statement to its innermost loop.
    stmt_loops: dict[int, Loop] = {}
    for loop in sorted(loops, key=lambda loop: len(loop.blocks)):
        for block in loop.blocks:
            for statement in block.statements:
                stmt_loops.setdefault(id(statement), loop)

    return LoopInfo(cfg, loops, stmt_loops)


class LoopAnalysisPass(Pass[Function]):
    """Pass that records the natural loops of a function."""

    def run(self, program: Function, context: PassContext) -> Function:
        context.set_result(self, compute_loop_info(glam_build_cfg(program)))
        return program
