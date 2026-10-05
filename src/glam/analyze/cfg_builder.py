"""Control-flow graph construction shared by the Glam and Logic IRs.

Both IRs share the same structured control flow, so ``CFGBuilder`` builds the
graph for loops, branches, and terminators, and each IR's builder
(``core.cfg_builder`` and ``logic.cfg_builder``) decides how its own
statements are placed into basic blocks. Loop and branch predicates,
terminators, and control-flow joins form their own CFG boundaries.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ..ir.glam_nodes import Node
from ..ir.logic_nodes import LogicNode

# A node of either IR; the shared builder only inspects control-flow structure.
IRNode = Node | LogicNode


class CFGBuilder(ABC):
    """Build the control-flow structure shared by the Glam and Logic IRs."""

    def __init__(self) -> None:
        self.cfg = ControlFlowGraph()
        self.current_block: BasicBlock | None = self.cfg.entry_block

    def _ensure_current_block(self) -> BasicBlock:
        if self.current_block is None:
            self.current_block = self.cfg.new_block()
        return self.current_block

    def _emit(self, statement: IRNode) -> None:
        self._ensure_current_block().add_statement(statement)

    def _emit_isolated(self, statement: IRNode) -> None:
        """Emit ``statement`` in a basic block of its own."""
        current_block = self._ensure_current_block()
        if current_block.statements:
            isolated_block = self.cfg.new_block()
            current_block.add_successor(isolated_block)
            self.current_block = isolated_block
        self._emit(statement)
        next_block = self.cfg.new_block()
        self._ensure_current_block().add_successor(next_block)
        self.current_block = next_block

    def _start_terminator_block(self) -> BasicBlock:
        current_block = self._ensure_current_block()
        if current_block.statements:
            terminator_block = self.cfg.new_block()
            current_block.add_successor(terminator_block)
            self.current_block = terminator_block
        return self._ensure_current_block()

    def _build_block(
        self,
        bodies: tuple[IRNode, ...],
        break_block: BasicBlock | None,
        continue_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None:
        for statement in bodies:
            if self.current_block is None:
                return
            self._build(statement, break_block, continue_block, return_block)

    @abstractmethod
    def _build(
        self,
        node: IRNode,
        break_block: BasicBlock | None,
        continue_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None: ...

    def _build_jump(self, node: IRNode, target: BasicBlock | None, name: str) -> None:
        if target is None:
            raise ValueError(f"{name} is only valid inside a loop")
        self._start_terminator_block()
        self._emit(node)
        self._ensure_current_block().add_successor(target)
        self.current_block = None

    def _build_if_else(
        self,
        cond: IRNode,
        if_bodies: tuple[IRNode, ...],
        else_bodies: tuple[IRNode, ...],
        break_block: BasicBlock | None,
        continue_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None:
        before_block = self._ensure_current_block()
        condition_block = self.cfg.new_block()
        if_block = self.cfg.new_block()
        else_block = self.cfg.new_block()
        after_block = self.cfg.new_block()
        before_block.add_successor(condition_block)

        self.current_block = condition_block
        self._emit(cond)
        condition_block.add_successor(if_block)
        condition_block.add_successor(else_block)

        self.current_block = if_block
        self._build_block(if_bodies, break_block, continue_block, return_block)
        if_reaches_after = self.current_block is not None
        if if_reaches_after:
            self.current_block.add_successor(after_block)

        self.current_block = else_block
        self._build_block(else_bodies, break_block, continue_block, return_block)
        else_reaches_after = self.current_block is not None
        if else_reaches_after:
            self.current_block.add_successor(after_block)

        self.current_block = after_block if if_reaches_after or else_reaches_after else None

    def _build_loop(
        self, header: IRNode, bodies: tuple[IRNode, ...], return_block: BasicBlock
    ) -> None:
        before_block = self._ensure_current_block()
        header_block = self.cfg.new_block()
        loop_block = self.cfg.new_block()
        after_block = self.cfg.new_block()
        before_block.add_successor(header_block)

        self.current_block = header_block
        self._emit(header)
        header_block.add_successor(loop_block)
        header_block.add_successor(after_block)

        self.current_block = loop_block
        self._build_block(bodies, after_block, header_block, return_block)
        if self.current_block is not None:
            self.current_block.add_successor(header_block)
        self.current_block = after_block

    def _build_function(self, name: str, bodies: tuple[IRNode, ...]) -> ControlFlowGraph:
        self.cfg.block_name = name
        function_entry = self.cfg.new_block()
        function_exit = self.cfg.new_block()
        self.cfg.entry_block.add_successor(function_entry)

        self.current_block = function_entry
        self._build_block(bodies, None, None, function_exit)
        if self.current_block is not None:
            self.current_block.add_successor(function_exit)
        function_exit.add_successor(self.cfg.exit_block)
        return self.cfg
