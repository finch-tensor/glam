"""Find the inputs of each fixpoint loop, the tensors an iteration reads
before it writes them, and which the loop writes, e.g. level and frontier,
but not unvisited, which is written before it is read, or G, which the loop
does not write, in

    fixpoint(level)
        level[i] = level[i] | (frontier[i] * level_idx[])
        unvisited[i] = level[i] == 0
        frontier[j] or= frontier[i] and G[i, j] and unvisited[j]
    end

An iteration leaving every input unchanged leaves every later iteration
unchanged too, so the loop has reached its fixpoint. A tensor the loop does
not write is loop invariant, and need not be compared.

A write in a nested loop or branch may not run, so it does not hide a read
before it.
"""

from __future__ import annotations

from ...ir.core_nodes import (
    Alias,
    FixpointLoop,
    Function,
    IfElse,
    Node,
    While,
)
from ..passes import GlamPassContext, Pass
from ..utils import nested_statements
from .liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)

# The inputs of each fixpoint loop, keyed by the id of the loop.
FixpointInputs = dict[int, tuple[Alias, ...]]


def _direct_reads(statement: Node) -> set[Alias]:
    """The aliases statement reads, without those of nested statements."""
    match statement:
        case While(cond, _) | IfElse(cond, _, _):
            return get_variables_in_expr(cond)
        case FixpointLoop(tnss, _):
            return set(tnss)
        case _:
            return get_variables_in_stmt(statement)


def _nested_reads(statement: Node) -> set[Alias]:
    return {
        alias
        for nested in nested_statements((statement,))
        for alias in _direct_reads(nested)
    }


def _upward_exposed(bodies: tuple[Node, ...]) -> set[Alias]:
    """The aliases bodies may read before writing them."""
    live: set[Alias] = set()
    for statement in reversed(bodies):
        if isinstance(statement, (While, IfElse, FixpointLoop)):
            live |= _nested_reads(statement)
        else:
            live -= get_definitions_in_stmt(statement)
            live |= get_variables_in_stmt(statement)
    return live


def fixpoint_inputs(loop: FixpointLoop) -> tuple[Alias, ...]:
    """The inputs of loop, sorted by name."""
    writes = {
        alias
        for statement in nested_statements(loop.bodies)
        for alias in get_definitions_in_stmt(statement)
    }
    inputs = _upward_exposed(loop.bodies) & writes
    return tuple(sorted(inputs, key=lambda alias: alias.name))


class FixpointInputsAnalysisPass(Pass[Function]):
    """Pass that records the inputs of each fixpoint loop, keyed by the id of
    the loop."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        context.set_result(
            self,
            {
                id(statement): fixpoint_inputs(statement)
                for statement in nested_statements(program.body.bodies)
                if isinstance(statement, FixpointLoop)
            },
        )
        return program
