"""Build Glam IR control-flow graphs with lowering-friendly basic blocks.

Contiguous ordinary Einsums with no control-flow boundary share a basic block.
Each eager-only Einsum occupies its own basic block, with separate predecessor
and successor blocks, so it can be interpreted without splitting Finch Logic
plans.
"""

from __future__ import annotations

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ...ir.glam_nodes import (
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
from ...ir.glam_op import EagerOnlyOp
from ..cfg_builder import CFGBuilder


class GlamCFGBuilder(CFGBuilder):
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


def glam_build_cfg(function: Function) -> ControlFlowGraph:
    """Build a control-flow graph for a Glam IR function."""
    return GlamCFGBuilder().build(function)
