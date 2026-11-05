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

A write in a branch hides a read before it only if the other branch writes
too, and a write in a nested loop, which may not run, hides none. A read after
a write in the same branch or loop body is not exposed, e.g. the stored count
of an active set computed and used in one branch.

The aliases GlamPassContext.recomputed holds, such as active sets and their
buffers, are written by every iteration from the inputs before they are
read, so they are no inputs. They look like ones when FormatSwapping writes
and reads them in different branches on the same flag.
"""

from __future__ import annotations

from collections.abc import Set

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


def _upward_exposed(
    bodies: tuple[Node, ...], live: frozenset[Alias] = frozenset()
) -> set[Alias]:
    """The aliases bodies may read before writing them, given the aliases
    live after them."""
    exposed = set(live)
    for statement in reversed(bodies):
        match statement:
            case IfElse(cond, if_bodies, else_bodies):
                after = frozenset(exposed)
                exposed = (
                    _upward_exposed(if_bodies, after)
                    | _upward_exposed(else_bodies, after)
                    | get_variables_in_expr(cond)
                )
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                # The body may run any number of times, so a read in one
                # iteration may precede a write in the iteration before it.
                if isinstance(statement, While):
                    exposed |= get_variables_in_expr(statement.cond)
                else:
                    exposed |= set(statement.tnss)
                while True:
                    grown = exposed | _upward_exposed(loop_bodies, frozenset(exposed))
                    if grown == exposed:
                        break
                    exposed = grown
            case _:
                exposed -= get_definitions_in_stmt(statement)
                exposed |= get_variables_in_stmt(statement)
    return exposed


def fixpoint_inputs(
    loop: FixpointLoop, recomputed: Set[Alias] = frozenset()
) -> tuple[Alias, ...]:
    """The inputs of loop, sorted by name, without the aliases recomputed,
    which every iteration writes from the inputs before reading them."""
    writes = {
        alias
        for statement in nested_statements(loop.bodies)
        for alias in get_definitions_in_stmt(statement)
    }
    inputs = (_upward_exposed(loop.bodies) & writes) - recomputed
    return tuple(sorted(inputs, key=lambda alias: alias.name))


class FixpointInputsAnalysisPass(Pass[Function]):
    """Pass that records the inputs of each fixpoint loop, keyed by the id of
    the loop."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        context.set_result(
            self,
            {
                id(statement): fixpoint_inputs(statement, context.recomputed)
                for statement in nested_statements(program.body.bodies)
                if isinstance(statement, FixpointLoop)
            },
        )
        return program
