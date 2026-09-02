from __future__ import annotations

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph


class Loop:
    """
    Representation of a natural loop in the CFG.

    Attributes:
        header: The entry header BasicBlock of the loop.
        blocks: Set of all BasicBlocks belonging to this loop.
        parent: Containing parent Loop if nested, otherwise None.
        sub_loops: List of nested inner Loop instances.
    """

    def __init__(
        self,
        header: BasicBlock,
        blocks: set[BasicBlock],
        parent: Loop | None = None,
    ) -> None:
        self.header = header
        self.blocks = set(blocks)
        self.parent = parent
        self.sub_loops: list[Loop] = []

    def contains(self, block: BasicBlock | str) -> bool:
        """Check if a basic block (or block id) is contained in this loop."""
        if isinstance(block, str):
            return any(b.id == block for b in self.blocks)
        return block in self.blocks

    def is_loop_header(self, block: BasicBlock | str) -> bool:
        """Check if a block is the entry header of this loop."""
        bid = block.id if isinstance(block, BasicBlock) else block
        return self.header.id == bid

    def __repr__(self) -> str:
        block_ids = sorted(b.id for b in self.blocks)
        return f"Loop(header={self.header.id}, blocks={block_ids})"


class LoopInfo:
    """
    CFG Loop analysis provider similar to LLVM LoopInfo.

    Computes dominators, detects back-edges, constructs natural loops,
    and maps every basic block to its containing loop.
    """

    def __init__(self, cfg: ControlFlowGraph) -> None:
        self.cfg = cfg
        self.loops: list[Loop] = []
        self.block_to_loop: dict[str, Loop] = {}
        self._analyze()

    def _compute_dominators(self) -> dict[str, set[str]]:
        all_blocks = list(self.cfg.blocks.values())
        all_ids = set(self.cfg.blocks.keys())
        dom = {b.id: set(all_ids) for b in all_blocks}
        entry_id = self.cfg.entry_block.id
        dom[entry_id] = {entry_id}

        changed = True
        while changed:
            changed = False
            for b in all_blocks:
                if b.id == entry_id:
                    continue
                if b.predecessors:
                    pred_doms = [dom[p.id] for p in b.predecessors]
                    new_dom = {b.id} | set.intersection(*pred_doms)
                else:
                    new_dom = {b.id}
                if new_dom != dom[b.id]:
                    dom[b.id] = new_dom
                    changed = True
        return dom

    def _analyze(self) -> None:
        dom = self._compute_dominators()
        header_to_blocks: dict[str, set[BasicBlock]] = {}

        # Identify back-edges: u -> v where v in dom[u]
        for u in self.cfg.blocks.values():
            for v in u.successors:
                if v.id in dom[u.id]:
                    if v.id not in header_to_blocks:
                        header_to_blocks[v.id] = set()
                    loop_blocks = {v, u}
                    stack = []
                    if u.id != v.id:
                        stack.append(u)
                    while stack:
                        curr = stack.pop()
                        for pred in curr.predecessors:
                            if pred not in loop_blocks:
                                loop_blocks.add(pred)
                                stack.append(pred)
                    header_to_blocks[v.id] |= loop_blocks

        raw_loops: list[Loop] = []
        for header_id, blocks in header_to_blocks.items():
            header_block = self.cfg.blocks[header_id]
            raw_loops.append(Loop(header_block, blocks))

        raw_loops.sort(key=lambda l: len(l.blocks))

        for loop in raw_loops:
            for b in loop.blocks:
                if b.id not in self.block_to_loop:
                    self.block_to_loop[b.id] = loop

        for i, l1 in enumerate(raw_loops):
            for l2 in raw_loops[i + 1 :]:
                if l1.blocks.issubset(l2.blocks):
                    l1.parent = l2
                    l2.sub_loops.append(l1)
                    break
            if l1.parent is None:
                self.loops.append(l1)

    def get_loop_for(self, block: BasicBlock | str) -> Loop | None:
        """Return the innermost Loop that contains the specified block, or None."""
        bid = block.id if isinstance(block, BasicBlock) else block
        return self.block_to_loop.get(bid)

    def is_in_loop(self, block: BasicBlock | str) -> bool:
        """Check if the specified block is part of any loop."""
        return self.get_loop_for(block) is not None

    def get_loop_depth(self, block: BasicBlock | str) -> int:
        """Return the nesting depth of the loop containing the specified block."""
        loop = self.get_loop_for(block)
        depth = 0
        while loop is not None:
            depth += 1
            loop = loop.parent
        return depth


def is_block_in_loop(block: BasicBlock) -> bool:
    """Helper to check if a block is within a loop in the CFG."""
    visited: set[BasicBlock] = set()
    queue: list[BasicBlock] = list(block.successors)
    while queue:
        curr = queue.pop(0)
        if curr == block:
            return True
        if curr not in visited:
            visited.add(curr)
            queue.extend(curr.successors)
    return False
