"""Find custom constructors which recompute the result of an earlier one, e.g.
the second transpose of

    G_T_1 = transpose(G)
    G_T_2 = transpose(G)

which InsertPushPullTraversal adds for each statement that reads G, and
LoopInvariantCodeMotion moves before the same loop.

A forward dataflow analysis finds the constructors available at each
statement: those which reach it along every path, with neither their result
nor any of their arguments redefined since. A constructor T2 = f(args) is a
duplicate of the available T1 = f(args) when

    1. T1 and T2 have the same format,
    2. each is defined only once, and neither is an argument of the function,
       so every read of T2 may read T1 instead, and
    3. T2 is not returned.

Custom constructors have no side effects, so a duplicate is safe to remove.
The duplicates, each mapped to the alias it may be replaced by, are the
result of the pass.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from finch.symbolic.dataflow import DataFlowAnalysis
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Alias,
    Expression,
    Function,
    Literal,
    Node,
    Return,
    FunctionCall,
)
from ..passes import GlamPassContext, Pass
from .liveness_analysis import get_definitions_in_stmt, get_variables_in_expr

# A custom constructor, by its name and arguments.
Key = tuple[Literal, tuple[Alias | Expression, ...]]
# The constructors available at a statement, mapping each to its result.
Available = dict[Key, Alias]


def transfer_constructors(statement: Node, available: Available) -> Available:
    """The constructors available after statement, given those available
    before."""
    defined = get_definitions_in_stmt(statement)
    available = {
        key: tns
        for key, tns in available.items()
        if tns not in defined
        and not any(get_variables_in_expr(arg) & defined for arg in key[1])
    }
    match statement:
        case FunctionCall(tns, name, args) if not statement.is_allocation:
            available.setdefault((name, args), tns)
    return available


class AvailableConstructorsAnalysis(DataFlowAnalysis):
    """Forward dataflow analysis that computes the custom constructors
    available on entry to each basic block."""

    def stmt_str(self, stmt: Node, state: Available) -> str:
        constructors = ", ".join(
            f"{tns} = {name.val}{args}" for (name, args), tns in state.items()
        )
        return f"Constructors: {{{constructors}}} | Stmt: {stmt}"

    def transfer(self, stmts: list[Node], state: Available) -> Available:
        for statement in stmts:
            state = transfer_constructors(statement, state)
        return state

    def join(self, state_1: Available, state_2: Available) -> Available:
        return {key: tns for key, tns in state_1.items() if state_2.get(key) == tns}

    def direction(self) -> str:
        return "forward"


def _definition_counts(program: Function, context: GlamPassContext) -> Counter[Alias]:
    """The number of definitions of each alias, the arguments of program
    counted as one each."""
    counts = Counter(program.args)
    for block in context.cfg.blocks.values():
        for statement in block.statements:
            counts.update(get_definitions_in_stmt(statement))
    return counts


def _returned(context: GlamPassContext) -> set[Alias]:
    return {
        alias
        for block in context.cfg.blocks.values()
        for statement in block.statements
        if isinstance(statement, Return)
        for alias in statement.args
    }


def find_duplicates(
    program: Function,
    context: GlamPassContext,
    formats: Mapping[Alias, FiberTensorFType],
) -> dict[Alias, Alias]:
    """The custom constructors of program which duplicate an available one,
    mapped to its result."""
    analysis = AvailableConstructorsAnalysis(context.cfg)
    analysis.analyze()
    counts = _definition_counts(program, context)
    returned = _returned(context)
    duplicates: dict[Alias, Alias] = {}
    for block in context.cfg.blocks.values():
        available = analysis.input_states[block.id]
        for statement in block.statements:
            match statement:
                case FunctionCall(tns, name, args) if (
                    not statement.is_allocation
                    and                     (original := available.get((name, args))) is not None
                    and formats[original] == formats[tns]
                    and counts[original] == 1
                    and counts[tns] == 1
                    and tns not in returned
                ):
                    duplicates[tns] = original
            available = transfer_constructors(statement, available)
    return duplicates


class DuplicateConstructorAnalysisPass(Pass[Function]):
    """Pass that records the custom constructors which duplicate an earlier
    one, each mapped to the result of that one."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        context.set_result(self, find_duplicates(program, context, context.formats))
        return program
