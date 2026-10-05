"""Build Logic IR control-flow graphs."""

from __future__ import annotations

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ...ir import logic_nodes as lgc
from ..cfg_builder import CFGBuilder


class LogicCFGBuilder(CFGBuilder):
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


def logic_build_cfg(function: lgc.Function) -> ControlFlowGraph:
    """Build a control-flow graph for a Logic IR function."""
    return LogicCFGBuilder().build(function)
