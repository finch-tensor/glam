"""Build GLAM control-flow graphs with lowering-friendly basic blocks.

Both IRs share the same structured control flow, so ``_CFGBuilder`` builds
the graph for loops, branches, and terminators, and each IR's builder decides
how its own statements are placed into basic blocks.

In the Glam IR, contiguous ordinary Einsums with no control-flow boundary
share a basic block. Each eager-only Einsum occupies its own basic block, with
separate predecessor and successor blocks, so it can be interpreted without
splitting Finch Logic plans. Loop and branch predicates, terminators, and
control-flow joins form their own CFG boundaries.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ..ir import logic_nodes as lgc
from ..ir.glam_nodes import (
    Body,
    Break,
    Call,
    Continue,
    Einsum,
    ForLoop,
    Function,
    IfElse,
    Node,
    Return,
    While,
)
from ..ir.glam_op import EagerOnlyOp

# A node of either IR; the shared builder only inspects control-flow structure.
IRNode = Node | lgc.LogicNode


class _CFGBuilder(ABC):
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


class GlamCFGBuilder(_CFGBuilder):
    """Build a control-flow graph from a Glam IR function."""

    @staticmethod
    def _is_eager_only_einsum(statement: Einsum) -> bool:
        return (
            isinstance(statement.arg, Call)
            and isinstance(statement.arg.op.val, EagerOnlyOp)
        )

    def _build(
        self,
        node: Node,
        break_block: BasicBlock | None,
        continue_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None:
        match node:
            case Body(bodies):
                self._build_block(bodies, break_block, continue_block, return_block)
            case Einsum() as einsum:
                if self._is_eager_only_einsum(einsum):
                    self._emit_isolated(einsum)
                else:
                    self._emit(einsum)
            case Return():
                self._build_jump(node, return_block, "return")
            case Break():
                self._build_jump(node, break_block, "break")
            case Continue():
                self._build_jump(node, continue_block, "continue")
            case IfElse(cond, if_bodies, else_bodies):
                self._build_if_else(
                    cond, if_bodies, else_bodies, break_block, continue_block, return_block
                )
            case While(cond, bodies):
                self._build_loop(cond, bodies, return_block)
            case ForLoop(_, iterable, bodies):
                self._build_loop(iterable, bodies, return_block)
            case _:
                raise NotImplementedError(f"Cannot build a CFG for {type(node).__name__}")

    def build(self, function: Function) -> ControlFlowGraph:
        return self._build_function(str(function.name.val), function.body.bodies)


class LogicCFGBuilder(_CFGBuilder):
    """Build a control-flow graph from a Logic IR function.

    Each eager ``Query`` occupies its own basic block, as eager-only Einsums do
    in the Glam IR. Finch Logic ``Plan``s are emitted into the current block.
    """

    def _build(
        self,
        node: lgc.LogicNode,
        break_block: BasicBlock | None,
        continue_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None:
        match node:
            case lgc.Plan():
                self._emit(node)
            case lgc.Query():
                self._emit_isolated(node)
            case lgc.Return():
                self._build_jump(node, return_block, "return")
            case lgc.Break():
                self._build_jump(node, break_block, "break")
            case lgc.Continue():
                self._build_jump(node, continue_block, "continue")
            case lgc.IfElse(cond, if_bodies, else_bodies):
                self._build_if_else(
                    cond, if_bodies, else_bodies, break_block, continue_block, return_block
                )
            case lgc.While(cond, bodies):
                self._build_loop(cond, bodies, return_block)
            case lgc.ForLoop(_, iterable, bodies):
                self._build_loop(iterable, bodies, return_block)
            case _:
                raise NotImplementedError(f"Cannot build a CFG for {type(node).__name__}")

    def build(self, function: lgc.Function) -> ControlFlowGraph:
        return self._build_function(str(function.name.val), function.bodies)


def glam_build_cfg(function: Function) -> ControlFlowGraph:
    """Build a control-flow graph for a Glam IR function."""
    return GlamCFGBuilder().build(function)


def logic_build_cfg(function: lgc.Function) -> ControlFlowGraph:
    """Build a control-flow graph for a Logic IR function."""
    return LogicCFGBuilder().build(function)
