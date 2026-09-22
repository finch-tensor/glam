from __future__ import annotations

from typing import cast

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ..nodes import (
    Assign,
    Block,
    Break,
    For,
    Function,
    GlamNode,
    GlamStatement,
    If,
    Module,
    NumberedStatement,
    Return,
    While,
)


def number_statements(node: GlamNode, sid: int = 0) -> tuple[GlamNode, int]:
    """
    Recursively traverse the AST and wrap each statement in a NumberedStatement
    with a unique id.

    Args:
        node: The root node of the AST to number.
        sid: The starting statement id for numbering. Defaults to 0.

    Returns:
        A tuple containing the new AST with numbered statements and the next
        available statement id.
    """

    def go(node: GlamNode) -> GlamNode:
        match node:
            case Module(funcs):
                return Module(
                    cast(tuple[Function, ...], tuple(go(f) for f in funcs))
                )
            case Function(name, args, body, defaults):
                return Function(
                    name,
                    args,
                    cast(Block, go(body)),
                    tuple(cast(GlamNode, go(d)) for d in defaults),
                )
            case Block(bodies):
                new_bodies: list[GlamStatement] = []
                for b in bodies:
                    b2 = go(b)
                    if isinstance(b2, Block):
                        new_bodies.extend(b2.body)
                    else:
                        new_bodies.append(cast(GlamStatement, b2))
                return Block(tuple(new_bodies))
            case If(cond, body, else_body):
                new_else = (
                    cast(Block, go(else_body))
                    if else_body is not None
                    else None
                )
                return If(cond, cast(Block, go(body)), new_else)
            case While(cond, body):
                return While(cond, cast(Block, go(body)))
            case For(target, iter, body):
                return For(target, iter, cast(Block, go(body)))
            case node:
                if isinstance(node, (Assign, Return, Break)):
                    nonlocal sid
                    s = NumberedStatement(node, sid)
                    sid += 1
                    return s
                return node

    return go(node), sid


def glam_desugar(node: GlamNode) -> GlamNode:
    """
    Lower surface syntax to a core AST shape before CFG construction.

    - Make function parameters explicit in the function body so they get statement ids
      and can be referenced in the CFG (e.g. desugar `def f(x): return x + 1` to
      `def f(x): x = x; return x + 1` so that parameter `x` gets a statement id).
    """

    def go(node: GlamNode) -> GlamNode:
        """Recursively desugar the AST."""
        match node:
            case Module(funcs):
                return Module(
                    cast(tuple[Function, ...], tuple(go(f) for f in funcs))
                )
            case Function(name, args, body, defaults):
                body_2 = cast(Block, go(body))
                func_prologue = tuple((Assign(arg, arg)) for arg in args)
                return Function(
                    name, args, Block((*func_prologue, *body_2.body)), defaults
                )
            case Block(bodies):
                new_bodies: list[GlamStatement] = []
                for b in bodies:
                    b2 = go(b)
                    new_bodies.append(cast(GlamStatement, b2))
                return Block(tuple(new_bodies))
            case If(cond, body, else_body):
                new_else = (
                    cast(Block, go(else_body))
                    if else_body is not None
                    else None
                )
                return If(cond, cast(Block, go(body)), new_else)
            case While(cond, body):
                return While(cond, cast(Block, go(body)))
            case For(target, iter, body):
                return For(target, iter, cast(Block, go(body)))
            case node:
                return node

    return go(node)


class GlamCFGBuilder:
    """Incrementally builds control-flow graph for Glam IR."""

    def __init__(self) -> None:
        self.cfg: ControlFlowGraph = ControlFlowGraph()
        self.current_block: BasicBlock = self.cfg.entry_block

    def emit(self, stmt: GlamNode) -> None:
        """Add a statement to the current block."""
        self.current_block.add_statement(stmt)

    def build(self, node: GlamNode) -> ControlFlowGraph:
        return self(node)

    def __call__(
        self,
        node: GlamNode,
        break_block: BasicBlock | None = None,
        return_block: BasicBlock | None = None,
    ) -> ControlFlowGraph:
        match node:
            case Assign():
                self.emit(node)
            case NumberedStatement(stmt, _):
                match stmt:
                    case Return(_):
                        self.emit(node)
                        assert return_block
                        self.current_block.add_successor(return_block)
                        unreachable_block = self.cfg.new_block()
                        self.current_block = unreachable_block
                    case Break():
                        self.emit(node)
                        assert break_block
                        self.current_block.add_successor(break_block)
                        unreachable_block = self.cfg.new_block()
                        self.current_block = unreachable_block
                    case _:
                        self.emit(node)
            case Block(bodies):
                for body in bodies:
                    self(body, break_block, return_block)
            case If(cond, body, else_body):
                before_block = self.current_block
                self.emit(cond)

                if_block = self.cfg.new_block()
                else_block = self.cfg.new_block()
                after_block = self.cfg.new_block()

                before_block.add_successor(if_block)
                before_block.add_successor(else_block)

                self.current_block = if_block
                self(body, break_block, return_block)
                self.current_block.add_successor(after_block)

                self.current_block = else_block
                if else_body is not None:
                    self(else_body, break_block, return_block)
                self.current_block.add_successor(after_block)

                self.current_block = after_block
            case While(cond, body):
                before_block = self.current_block
                header_block = self.cfg.new_block()
                body_block = self.cfg.new_block()
                after_block = self.cfg.new_block()

                # Keep the loop test in its own header block.  Besides being
                # the conventional CFG shape, this makes values consumed by
                # the test ordinary live outputs of the predecessor block.
                before_block.add_successor(header_block)

                self.current_block = header_block
                self.emit(cond)
                header_block.add_successor(body_block)
                header_block.add_successor(after_block)

                self.current_block = body_block
                self(body, after_block, return_block)
                self.current_block.add_successor(header_block)
                self.current_block = after_block
            case For(_, iter, body):
                before_block = self.current_block
                body_block = self.cfg.new_block()
                after_block = self.cfg.new_block()

                before_block.add_successor(body_block)
                before_block.add_successor(after_block)

                self.current_block = body_block
                self.emit(iter)
                self(body, after_block, return_block)

                self.current_block.add_successor(body_block)
                self.current_block.add_successor(after_block)
                self.current_block = after_block

            case Function(func_name, _, body, _):
                self.cfg.block_name = str(func_name.val)

                func_entry_block = self.cfg.new_block()
                func_exit_block = self.cfg.new_block()

                self.cfg.entry_block.add_successor(func_entry_block)

                self.current_block = func_entry_block
                self(body, break_block, func_exit_block)

                self.current_block.add_successor(func_exit_block)
                func_exit_block.add_successor(self.cfg.exit_block)

            case node:
                raise NotImplementedError(node, "GlamCFGBuilder")

        return self.cfg


def glam_build_cfg(node: GlamNode) -> ControlFlowGraph:
    """
    Build control-flow graph for a Glam AST node.

    Args:
        node: Root GlamNode to build CFG for.

    Returns:
        ControlFlowGraph: The constructed control-flow graph.
    """
    ctx = GlamCFGBuilder()
    return ctx.build(node)
