"""Build control-flow graphs for the Glam IR.

CFGBuilder builds the graph for loops, branches, and terminators, and
GlamCFGBuilder decides how statements are placed into basic blocks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ..ir.core_nodes import (
    Body,
    Break,
    Continue,
    Einsum,
    Function,
    IfElse,
    InplaceEinsum,
    Node,
    Return,
    While,
)
from ..ir.glam_op import is_eager_einsum


@dataclass(frozen=True)
class LoopRegion:
    """A while loop headed by the block which evaluates its condition. body
    is the id of the first block of the loop body, and exit that of the block
    after the loop."""

    body: str
    exit: str


@dataclass(frozen=True)
class BranchRegion:
    """An if-else headed by the block which evaluates its condition. The
    branches start at the blocks with ids if_entry and else_entry, and meet
    at the block with id join."""

    if_entry: str
    else_entry: str
    join: str


class StructuredCFG(ControlFlowGraph):
    """A control-flow graph which records the loop or branch that each
    condition block heads, so the structured program can be rebuilt from it."""

    def __init__(self) -> None:
        super().__init__()
        # The region each condition block heads, keyed by the block's id.
        self.regions: dict[str, LoopRegion | BranchRegion] = {}


class CFGBuilder(ABC):
    """Build the control-flow structure of loops, branches, and terminators."""

    def __init__(self) -> None:
        self.cfg = StructuredCFG()
        self.current_block: BasicBlock | None = self.cfg.entry_block

    def _ensure_current_block(self) -> BasicBlock:
        if self.current_block is None:
            self.current_block = self.cfg.new_block()
        return self.current_block

    def _emit(self, statement: Node) -> None:
        self._ensure_current_block().add_statement(statement)

    def _emit_isolated(self, statement: Node) -> None:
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
        bodies: tuple[Node, ...],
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
        node: Node,
        break_block: BasicBlock | None,
        continue_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None: ...

    def _build_jump(self, node: Node, target: BasicBlock | None, name: str) -> None:
        if target is None:
            raise ValueError(f"{name} is only valid inside a loop")
        self._start_terminator_block()
        self._emit(node)
        self._ensure_current_block().add_successor(target)
        self.current_block = None

    def _build_if_else(
        self,
        cond: Node,
        if_bodies: tuple[Node, ...],
        else_bodies: tuple[Node, ...],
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
        self.cfg.regions[condition_block.id] = BranchRegion(
            if_block.id, else_block.id, after_block.id
        )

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
        self, header: Node, bodies: tuple[Node, ...], return_block: BasicBlock
    ) -> None:
        before_block = self._ensure_current_block()
        header_block = self.cfg.new_block()
        loop_block = self.cfg.new_block()
        after_block = self.cfg.new_block()
        before_block.add_successor(header_block)
        self.cfg.regions[header_block.id] = LoopRegion(loop_block.id, after_block.id)

        self.current_block = header_block
        self._emit(header)
        header_block.add_successor(loop_block)
        header_block.add_successor(after_block)

        self.current_block = loop_block
        self._build_block(bodies, after_block, header_block, return_block)
        if self.current_block is not None:
            self.current_block.add_successor(header_block)
        self.current_block = after_block

    def _build_function(self, name: str, bodies: tuple[Node, ...]) -> StructuredCFG:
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


class GlamCFGBuilder(CFGBuilder):
    """Build a control-flow graph from a Glam IR function."""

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
            case Einsum() if is_eager_einsum(node):
                self._emit_isolated(node)
            case Einsum() | InplaceEinsum():
                self._emit(node)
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
            case _:
                raise NotImplementedError(f"Cannot build a CFG for {type(node).__name__}")

    def build(self, function: Function) -> StructuredCFG:
        return self._build_function(str(function.name.val), function.body.bodies)


def glam_build_cfg(function: Function) -> StructuredCFG:
    """Build a control-flow graph for a Glam IR function."""
    return GlamCFGBuilder().build(function)


def is_kernel_statement(node: Node) -> bool:
    """Whether node is an Einsum which is compiled into a kernel."""
    return isinstance(node, (Einsum, InplaceEinsum)) and not is_eager_einsum(node)


def is_kernel_block(block: BasicBlock) -> bool:
    """Whether block is a run of Einsums which is compiled to one kernel.

    The builder puts eager Einsums, conditions and terminators in blocks of
    their own, so the Einsums of a block are either all compiled or none are.
    """
    return bool(block.statements) and is_kernel_statement(block.statements[0])


def kernel_blocks(function: Function) -> dict[int, tuple[Einsum | InplaceEinsum, ...]]:
    """The statements of each kernel block of function, keyed by the id of
    the block's first statement."""
    return {
        id(block.statements[0]): tuple(block.statements)
        for block in glam_build_cfg(function).blocks.values()
        if is_kernel_block(block)
    }
