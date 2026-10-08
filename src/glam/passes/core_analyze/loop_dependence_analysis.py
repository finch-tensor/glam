"""Loop dependence of the arguments of statements in natural loops.

An alias read by a statement is loop dependent when a statement of the
statement's innermost loop defines it, so its value may change between
iterations.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...ir.glam_nodes import Alias, Function, Node
from ..passes import Pass, PassContext
from .liveness_analysis import get_definitions_in_stmt, get_variables_in_stmt
from .loop_analysis import Loop, LoopAnalysisPass, LoopInfo


@dataclass
class LoopDefinitions:
    """Aliases defined inside a loop, and those defined outside it."""

    inside: set[Alias]
    # Includes the function arguments, which are defined before any loop.
    outside: set[Alias]


@dataclass
class LoopDependenceInfo:
    """Loop definitions of each statement's innermost loop."""

    _stmt_definitions: dict[int, LoopDefinitions]

    def get_loop_dependent_args(self, statement: Node) -> set[Alias]:
        """Return the aliases read by statement that its innermost loop defines."""
        definitions = self._stmt_definitions.get(id(statement))
        if definitions is None:
            return set()
        return get_variables_in_stmt(statement) & definitions.inside

    def is_defined_outside_loop(self, statement: Node, alias: Alias) -> bool:
        """Return whether alias has a definition outside statement's innermost loop."""
        definitions = self._stmt_definitions.get(id(statement))
        return definitions is not None and alias in definitions.outside


def _loop_definitions(
    loop: Loop, loop_info: LoopInfo, function: Function
) -> LoopDefinitions:
    inside: set[Alias] = set()
    outside: set[Alias] = set(function.args)
    for block in loop_info.cfg.blocks.values():
        defined = inside if loop.contains(block) else outside
        for statement in block.statements:
            defined.update(get_definitions_in_stmt(statement))
    return LoopDefinitions(inside, outside)


def compute_loop_dependence(
    function: Function, loop_info: LoopInfo
) -> LoopDependenceInfo:
    """Find the loop definitions of every statement in a loop."""
    loop_definitions = {
        id(loop): _loop_definitions(loop, loop_info, function)
        for loop in loop_info.loops
    }
    stmt_definitions: dict[int, LoopDefinitions] = {}
    for block in loop_info.cfg.blocks.values():
        for statement in block.statements:
            loop = loop_info.get_loop_for_stmt(statement)
            if loop is not None:
                stmt_definitions[id(statement)] = loop_definitions[id(loop)]
    return LoopDependenceInfo(stmt_definitions)


class LoopDependenceAnalysisPass(Pass[Function]):
    """Pass that records the loop dependent arguments of statements in loops."""

    def run(self, program: Function, context: PassContext) -> Function:
        loop_info = context.get_result(LoopAnalysisPass)
        context.set_result(self, compute_loop_dependence(program, loop_info))
        return program
