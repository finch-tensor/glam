"""Build control-flow graphs for the Glam IR."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ..ir import assembly_nodes as asm
from ..ir.core_nodes import (
    Alias,
    Body,
    Break,
    CustomConstructor,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    IndexAssign,
    Allocation,
    Literal,
    Node,
    Return,
    While,
)


@dataclass(frozen=True)
class LoopRegion:
    """A loop headed by the block which holds its condition, or for a
    fixpoint loop the loop without its bodies. body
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
    """The control-flow graph of a function, which records the loop or
    branch that each condition block heads, so the structured program can be
    rebuilt from it."""

    def __init__(self) -> None:
        super().__init__()
        self.name: Literal = Literal("")
        self.args: tuple[Alias, ...] = ()
        # The region each condition block heads, keyed by the block's id.
        self.regions: dict[str, LoopRegion | BranchRegion] = {}
        # The ids of the blocks which end with a break or return.
        self.jumps: set[str] = set()

    def map_blocks(self, f: Callable[[BasicBlock], list]) -> StructuredCFG:
        """A CFG with the blocks, edges and regions of this one, whose blocks
        hold the statements f gives for the blocks of this one."""
        mapped = StructuredCFG()
        mapped.block_name = self.block_name
        mapped.block_counter = self.block_counter
        mapped.name = self.name
        mapped.args = self.args
        mapped.regions = dict(self.regions)
        mapped.jumps = set(self.jumps)
        mapped.blocks = {block_id: BasicBlock(block_id) for block_id in self.blocks}
        for block in self.blocks.values():
            mapped_block = mapped.blocks[block.id]
            mapped_block.statements = f(block)
            for successor in block.successors:
                mapped_block.add_successor(mapped.blocks[successor.id])
        mapped.entry_block = mapped.blocks[self.entry_block.id]
        mapped.exit_block = mapped.blocks[self.exit_block.id]
        return mapped

    def rebuild(self, while_=While, if_else=IfElse) -> tuple[Node, ...]:
        """The statements of the program, with its loops and branches rebuilt
        as while_ and if_else nodes, and its fixpoint loops as FixpointLoops."""

        def region(start: BasicBlock, stop: BasicBlock) -> tuple[Node, ...]:
            bodies: list[Node] = []
            block = start
            while block is not stop:
                match self.regions.get(block.id):
                    case LoopRegion(body, exit):
                        (header,) = block.statements
                        loop_bodies = region(self.blocks[body], block)
                        if isinstance(header, FixpointLoop):
                            bodies.append(replace(header, bodies=loop_bodies))
                        else:
                            bodies.append(while_(header, loop_bodies))
                        block = self.blocks[exit]
                    case BranchRegion(if_entry, else_entry, join):
                        (cond,) = block.statements
                        join_block = self.blocks[join]
                        if_bodies = region(self.blocks[if_entry], join_block)
                        else_bodies = region(self.blocks[else_entry], join_block)
                        bodies.append(if_else(cond, if_bodies, else_bodies))
                        block = join_block
                    case None:
                        bodies.extend(block.statements)
                        if block.id in self.jumps or not block.successors:
                            break
                        (block,) = block.successors
            return tuple(bodies)

        return region(self.entry_block, self.exit_block)

    def is_kernel_block(self, block: BasicBlock) -> bool:
        """Whether block is a run of Einsums and index assignments which is
        compiled to one kernel.

        The builder puts initializations, custom constructors, conditions and
        terminators in blocks of their own, so a block whose first statement
        is an Einsum or an index assignment holds only those, and is a kernel
        block.
        """
        match block.statements:
            case [Einsum() | IndexAssign(), *_]:
                return True
            case _:
                return False

    def reverse_postorder(self) -> list[BasicBlock]:
        """The blocks reachable from the entry in reverse postorder, so that
        a block comes before the blocks it reaches without a back edge."""
        visited: set[str] = set()
        postorder: list[BasicBlock] = []

        def visit(block: BasicBlock) -> None:
            visited.add(block.id)
            # Successors are visited last to first, so the body of a loop or
            # the if branch of a branch, which the builder adds first, comes
            # before the blocks after it.
            for successor in reversed(block.successors):
                if successor.id not in visited:
                    visit(successor)
            postorder.append(block)

        visit(self.entry_block)
        return postorder[::-1]


class CoreCFGBuilder:
    """Build a control-flow graph from a Glam IR function."""

    def __init__(self) -> None:
        self.cfg = StructuredCFG()
        self.current_block: BasicBlock | None = self.cfg.entry_block

    def _ensure_current_block(self) -> BasicBlock:
        if self.current_block is None:
            self.current_block = self.cfg.new_block()
        return self.current_block

    def _emit(self, statement: Node) -> None:
        self._ensure_current_block().add_statement(statement)

    def _emit_isolated(self, statement: Node) -> BasicBlock:
        """Emit ``statement`` in a basic block of its own, which is returned."""
        current_block = self._ensure_current_block()
        if current_block.statements:
            isolated_block = self.cfg.new_block()
            current_block.add_successor(isolated_block)
            self.current_block = isolated_block
        self._emit(statement)
        isolated_block = self._ensure_current_block()
        next_block = self.cfg.new_block()
        isolated_block.add_successor(next_block)
        self.current_block = next_block
        return isolated_block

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
        return_block: BasicBlock,
    ) -> None:
        for statement in bodies:
            if self.current_block is None:
                return
            self._build(statement, break_block, return_block)

    def _build_jump(self, node: Node, target: BasicBlock | None, name: str) -> None:
        if target is None:
            raise ValueError(f"{name} is only valid inside a loop")
        self.cfg.jumps.add(self._start_terminator_block().id)
        self._emit(node)
        self._ensure_current_block().add_successor(target)
        self.current_block = None

    def _build_if_else(
        self,
        cond: Node,
        if_bodies: tuple[Node, ...],
        else_bodies: tuple[Node, ...],
        break_block: BasicBlock | None,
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
        self._build_block(if_bodies, break_block, return_block)
        if_reaches_after = self.current_block is not None
        if if_reaches_after:
            self.current_block.add_successor(after_block)

        self.current_block = else_block
        self._build_block(else_bodies, break_block, return_block)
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
        self._build_block(bodies, after_block, return_block)
        if self.current_block is not None:
            self.current_block.add_successor(header_block)
        self.current_block = after_block

    def _build(
        self,
        node: Node,
        break_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None:
        match node:
            case Body(bodies):
                self._build_block(bodies, break_block, return_block)
            case Allocation() | CustomConstructor():
                self._emit_isolated(node)
            case Einsum() | IndexAssign():
                self._emit(node)
            case Return():
                self._build_jump(node, return_block, "return")
            case Break():
                self._build_jump(node, break_block, "break")
            case IfElse(cond, if_bodies, else_bodies):
                self._build_if_else(
                    cond, if_bodies, else_bodies, break_block, return_block
                )
            case While(cond, bodies):
                self._build_loop(cond, bodies, return_block)
            case FixpointLoop(_, bodies):
                # The header holds the loop without its bodies, which rebuild
                # fills back in.
                self._build_loop(replace(node, bodies=()), bodies, return_block)
            case _:
                raise NotImplementedError(f"Cannot build a CFG for {type(node).__name__}")

    @staticmethod
    def build(function: Function) -> StructuredCFG:
        """Build a control-flow graph for a Glam IR function."""
        builder = CoreCFGBuilder()
        cfg = builder.cfg
        cfg.name = function.name
        cfg.args = function.args
        cfg.block_name = str(function.name.val)
        function_entry = cfg.new_block()
        function_exit = cfg.new_block()
        cfg.entry_block.add_successor(function_entry)

        builder.current_block = function_entry
        builder._build_block(function.body.bodies, None, function_exit)
        if builder.current_block is not None:
            builder.current_block.add_successor(function_exit)
        function_exit.add_successor(cfg.exit_block)
        return cfg


class AssemblyCFGBuilder(CoreCFGBuilder):
    """Build a control-flow graph from a Glam Assembly function, in which
    each kernel, initialization and custom constructor is a block of its own."""

    def _build(
        self,
        node: Node,
        break_block: BasicBlock | None,
        return_block: BasicBlock,
    ) -> None:
        match node:
            case asm.OpaqueFinchKernel() | asm.Initialize() | asm.CustomConstructor():
                self._emit_isolated(node)
            case asm.Release():
                self._emit(node)
            case asm.Return():
                self._build_jump(node, return_block, "return")
            case asm.Break():
                self._build_jump(node, break_block, "break")
            case asm.IfElse(cond, if_bodies, else_bodies):
                self._build_if_else(
                    cond, if_bodies, else_bodies, break_block, return_block
                )
            case asm.While(cond, bodies):
                self._build_loop(cond, bodies, return_block)
            case _:
                raise NotImplementedError(f"Cannot build a CFG for {type(node).__name__}")

    @staticmethod
    def build(function: asm.Function) -> StructuredCFG:
        """Build a control-flow graph for a Glam Assembly function."""
        builder = AssemblyCFGBuilder()
        cfg = builder.cfg
        cfg.name = function.name
        cfg.args = function.args
        cfg.block_name = str(function.name.val)
        function_entry = cfg.new_block()
        function_exit = cfg.new_block()
        cfg.entry_block.add_successor(function_entry)

        builder.current_block = function_entry
        builder._build_block(function.bodies, None, function_exit)
        if builder.current_block is not None:
            builder.current_block.add_successor(function_exit)
        function_exit.add_successor(cfg.exit_block)
        return cfg
