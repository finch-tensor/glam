"""Build GLAM control-flow graphs with lowering-friendly basic blocks.

Contiguous ordinary Einsums with no control-flow boundary share a basic block.
Each eager-only Einsum occupies its own basic block, with separate predecessor
and successor blocks, so it can be interpreted without splitting Finch Logic
plans. Loop and branch predicates, terminators, and control-flow joins form
their own CFG boundaries.
"""

from __future__ import annotations

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ..ir.nodes import (
    Body,
    Break,
    Call,
    Continue,
    Einsum,
    ForLoop,
    Function,
    IfElse,
    Node,
    OpaqueFinchLogicPlan,
    Return,
    While,
)
from ..ir.op import _EagerOnlyOp


class GlamCFGBuilder:
    """Build a control-flow graph from a GLAM function AST."""

    def __init__(self) -> None:
        self.cfg = ControlFlowGraph()
        self.current_block: BasicBlock | None = self.cfg.entry_block

    def _ensure_current_block(self) -> BasicBlock:
        if self.current_block is None:
            self.current_block = self.cfg.new_block()
        return self.current_block

    def _emit(self, statement: Node) -> None:
        self._ensure_current_block().add_statement(statement)

    @staticmethod
    def _is_eager_only_einsum(statement: Einsum) -> bool:
        return (
            isinstance(statement.arg, Call)
            and isinstance(statement.arg.op.val, _EagerOnlyOp)
        )

    def _emit_eager_only_einsum(self, statement: Einsum) -> None:
        current_block = self._ensure_current_block()
        if current_block.statements:
            eager_block = self.cfg.new_block()
            current_block.add_successor(eager_block)
            self.current_block = eager_block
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
        body: Body,
        break_block: BasicBlock | None,
        continue_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None:
        for statement in body.bodies:
            if self.current_block is None:
                return
            self._build(statement, break_block, continue_block, return_block)

    def _build(
        self,
        node: Node,
        break_block: BasicBlock | None,
        continue_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None:
        match node:
            case Body():
                self._build_block(node, break_block, continue_block, return_block)

            case Einsum() as einsum:
                if self._is_eager_only_einsum(einsum):
                    self._emit_eager_only_einsum(einsum)
                else:
                    self._emit(einsum)

            case OpaqueFinchLogicPlan():
                self._emit(node)

            case Return():
                self._start_terminator_block()
                self._emit(node)
                self._ensure_current_block().add_successor(return_block)
                self.current_block = None

            case Break():
                if break_block is None:
                    raise ValueError("break is only valid inside a loop")
                self._start_terminator_block()
                self._emit(node)
                self._ensure_current_block().add_successor(break_block)
                self.current_block = None

            case Continue():
                if continue_block is None:
                    raise ValueError("continue is only valid inside a loop")
                self._start_terminator_block()
                self._emit(node)
                self._ensure_current_block().add_successor(continue_block)
                self.current_block = None

            case IfElse(cond, if_bodies, else_bodies):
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
                self._build_block(
                    Body(if_bodies), break_block, continue_block, return_block
                )
                if_reaches_after = self.current_block is not None
                if if_reaches_after:
                    self.current_block.add_successor(after_block)

                self.current_block = else_block
                self._build_block(
                    Body(else_bodies), break_block, continue_block, return_block
                )
                else_reaches_after = self.current_block is not None
                if else_reaches_after:
                    self.current_block.add_successor(after_block)

                self.current_block = after_block if if_reaches_after or else_reaches_after else None

            case While(cond, bodies):
                before_block = self._ensure_current_block()
                header_block = self.cfg.new_block()
                loop_block = self.cfg.new_block()
                after_block = self.cfg.new_block()
                before_block.add_successor(header_block)

                self.current_block = header_block
                self._emit(cond)
                header_block.add_successor(loop_block)
                header_block.add_successor(after_block)

                self.current_block = loop_block
                self._build_block(Body(bodies), after_block, header_block, return_block)
                if self.current_block is not None:
                    self.current_block.add_successor(header_block)
                self.current_block = after_block

            case ForLoop(_, iterable, bodies):
                before_block = self._ensure_current_block()
                header_block = self.cfg.new_block()
                loop_block = self.cfg.new_block()
                after_block = self.cfg.new_block()
                before_block.add_successor(header_block)

                self.current_block = header_block
                self._emit(iterable)
                header_block.add_successor(loop_block)
                header_block.add_successor(after_block)

                self.current_block = loop_block
                self._build_block(Body(bodies), after_block, header_block, return_block)
                if self.current_block is not None:
                    self.current_block.add_successor(header_block)
                self.current_block = after_block

            case _:
                raise NotImplementedError(f"Cannot build a CFG for {type(node).__name__}")

    def build(self, function: Function) -> ControlFlowGraph:
        self.cfg.block_name = str(function.name.val)
        function_entry = self.cfg.new_block()
        function_exit = self.cfg.new_block()
        self.cfg.entry_block.add_successor(function_entry)

        self.current_block = function_entry
        self._build_block(function.body, None, None, function_exit)
        if self.current_block is not None:
            self.current_block.add_successor(function_exit)
        function_exit.add_successor(self.cfg.exit_block)
        return self.cfg


def glam_build_cfg(function: Function) -> ControlFlowGraph:
    """Build a control-flow graph for a GLAM function."""
    return GlamCFGBuilder().build(function)
