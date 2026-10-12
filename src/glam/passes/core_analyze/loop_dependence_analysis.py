"""Loop dependence of the arguments of statements in natural loops.

An alias read by a statement is loop dependent when another statement
within the same loop redefines it, so its value may change between
iterations.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...ir.core_nodes import Alias, Function, Node
from ..passes import Pass, GlamPassContext
from .liveness_analysis import get_definitions_in_stmt, get_variables_in_stmt
from .loop_analysis import Loop, LoopAnalysisPass, LoopInfo


def _loop_definitions(loop: Loop) -> set[Alias]:
    defined: set[Alias] = set()
    for block in loop.blocks:
        for statement in block.statements:
            defined.update(get_definitions_in_stmt(statement))
    return defined


@dataclass
class LoopDependenceInfo:
    """Aliases defined by each loop."""

    loop_info: LoopInfo
    loop_definitions: dict[Loop, set[Alias]]

    def get_loop_dependent_args(self, statement: Node) -> set[Alias]:
        """Return the aliases read by statement that its innermost loop defines."""
        loop = self.loop_info.get_loop_for_stmt(statement)
        if loop is None:
            return set()
        return get_variables_in_stmt(statement) & self.loop_definitions[loop]


def compute_loop_dependence(loop_info: LoopInfo) -> LoopDependenceInfo:
    """Find the aliases defined by every loop."""
    return LoopDependenceInfo(
        loop_info, {loop: _loop_definitions(loop) for loop in loop_info.loops}
    )


class LoopDependenceAnalysisPass(Pass[Function]):
    """Pass that records the loop dependent arguments of statements in loops."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        loop_info = context.get_result(LoopAnalysisPass)
        context.set_result(self, compute_loop_dependence(loop_info))
        return program
