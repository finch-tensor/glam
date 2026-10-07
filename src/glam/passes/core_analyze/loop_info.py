"""Natural loop detection over the CFG, modeled on LLVM's LoopInfo.

A back edge is an edge latch -> header where the header dominates the latch.
Every back edge into a header contributes to that header's natural loop, and
loops are nested by containment of their headers.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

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
    latches: list[BasicBlock]
    parent: Loop | None = None
    subloops: list[Loop] = field(default_factory=list)

    @property
    def depth(self) -> int:
        return 1 if self.parent is None else self.parent.depth + 1

    def contains(self, block: BasicBlock) -> bool:
        return any(member is block for member in self.blocks)

    @property
    def exiting_blocks(self) -> list[BasicBlock]:
        """Blocks inside the loop with a successor outside it."""
        return [
            block
            for block in self.blocks
            if any(not self.contains(successor) for successor in block.successors)
        ]

    @property
    def exit_blocks(self) -> list[BasicBlock]:
        """Blocks outside the loop with a predecessor inside it."""
        exits: list[BasicBlock] = []
        for block in self.blocks:
            for successor in block.successors:
                if not self.contains(successor) and successor not in exits:
                    exits.append(successor)
        return exits

    @property
    def preheader(self) -> BasicBlock | None:
        """The single outside predecessor of the header, if it only jumps there."""
        outside = [pred for pred in self.header.predecessors if not self.contains(pred)]
        if len(outside) == 1 and outside[0].successors == [self.header]:
            return outside[0]
        return None

    def __repr__(self) -> str:
        blocks = ", ".join(block.id for block in self.blocks)
        return f"Loop(header={self.header.id}, depth={self.depth}, blocks=[{blocks}])"


@dataclass
class LoopInfo:
    """Loop nest of a CFG, with a lookup from blocks and statements to loops."""

    cfg: ControlFlowGraph
    top_level_loops: list[Loop]
    loops: list[Loop]
    _block_loops: dict[str, Loop]
    _stmt_loops: dict[int, Loop]

    def get_loop_for(self, block: BasicBlock) -> Loop | None:
        """Return the innermost loop containing block."""
        return self._block_loops.get(block.id)

    def get_loop_for_stmt(self, statement: Node) -> Loop | None:
        """Return the innermost loop containing statement."""
        return self._stmt_loops.get(id(statement))

    def get_loop_depth(self, block: BasicBlock) -> int:
        loop = self.get_loop_for(block)
        return 0 if loop is None else loop.depth

    def is_loop_header(self, block: BasicBlock) -> bool:
        loop = self.get_loop_for(block)
        return loop is not None and loop.header is block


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
    """Find the natural loops of cfg and arrange them into a loop nest."""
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
            back_edges[header_id],
        )
        for header_id, header in headers.items()
    ]

    # Headers of distinct natural loops are either nested or disjoint, so the
    # parent of a loop is the smallest other loop containing its header.
    by_size = sorted(loops, key=lambda loop: len(loop.blocks))
    for index, loop in enumerate(by_size):
        loop.parent = next(
            (outer for outer in by_size[index + 1 :] if outer.contains(loop.header)),
            None,
        )
        if loop.parent is not None:
            loop.parent.subloops.append(loop)

    block_loops: dict[str, Loop] = {}
    for loop in by_size:
        for block in loop.blocks:
            block_loops.setdefault(block.id, loop)

    stmt_loops = {
        id(statement): loop
        for block_id, loop in block_loops.items()
        for statement in cfg.blocks[block_id].statements
    }

    return LoopInfo(
        cfg,
        [loop for loop in loops if loop.parent is None],
        loops,
        block_loops,
        stmt_loops,
    )


class LoopAnalysisPass(Pass[Function]):
    """Pass that records the loop nest of a function."""

    def run(self, program: Function, context: PassContext) -> Function:
        context.set_result(self, compute_loop_info(glam_build_cfg(program)))
        return program
