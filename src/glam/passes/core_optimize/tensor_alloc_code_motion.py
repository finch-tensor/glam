"""Move tensor allocations out of the loops they do not depend on, e.g. the
allocation of the fresh alias of RemoveReadWriteOverlapPass in

    while cond
        D' = Tensor(size(D, 0))
        D'[j] min= D[i] + G[i, j]
        D[j] = D'[j]
    end

becomes

    D' = Tensor(size(D, 0))
    while cond
        D'[j] min= D[i] + G[i, j]
        D[j] = D'[j]
    end

Passes allocate the aliases they introduce right above the statements which
write them, and leave moving the allocations out of loops to this pass.

An allocation of T in a loop is moved right before the loop when

    1. its shape is the same in every iteration
    2. T is not live on entry to the loop, so neither the code after the
       loop nor a later iteration reads a T from before the allocation, and
    3. no later iteration reads the created value: either nothing reads it,
       or the allocation is the only statement of the loop which writes T.

Allocations are moved one loop at a time until none moves, so they move out
of nested loops too.
"""

from __future__ import annotations

from finch.compile import size
from finch.symbolic.dataflow import BasicBlock

from ...ir.core_nodes import (
    Alias,
    Allocation,
    Body,
    Call,
    Expression,
    Function,
    Literal,
)
from ..core_analyze.liveness_analysis import (
    LivenessAnalysis,
    get_definitions_in_stmt,
    get_variables_in_expr,
)
from ..core_analyze.loop_analysis import Loop, compute_loop_info
from ..passes import Pass, GlamPassContext


def _is_invariant(arg: Expression, loop: Loop) -> bool:
    """Whether the extent arg is the same in every iteration of loop."""
    statements = [statement for block in loop.blocks for statement in block.statements]
    match arg:
        case Call(Literal(op), (Alias() as tns, Literal())) if op is size:
            return not any(
                isinstance(statement, Allocation) and statement.tns == tns
                for statement in statements
            )
        case _:
            defined = {
                alias
                for statement in statements
                for alias in get_definitions_in_stmt(statement)
            }
            return not get_variables_in_expr(arg) & defined


def _preheader(loop: Loop) -> BasicBlock:
    """The block the loop is entered from."""
    (preheader,) = (
        block for block in loop.header.predecessors if not loop.contains(block)
    )
    return preheader


class TensorAllocCodeMotion(Pass[Function]):
    """Pass that moves tensor allocations out of the loops they do not
    depend on."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        while True:
            hoisted = self._hoisted(context)
            if not hoisted:
                return program
            moved = {
                id(allocation)
                for allocations in hoisted.values()
                for allocation in allocations
            }
            # Each block drops the allocations hoisted out of it, and we
            # append the allocations that were hoisted into it.
            cfg = context.cfg.map_blocks(
                lambda block: [
                    *(
                        statement
                        for statement in block.statements
                        if id(statement) not in moved
                    ),
                    *hoisted.get(block.id, []),
                ]
            )
            program = Function(program.name, program.args, Body(cfg.rebuild()))
            context.rebuild_cfg(program)

    @staticmethod
    def _hoisted(context: GlamPassContext) -> dict[str, list[Allocation]]:
        """The allocations to move out of their innermost loop, keyed by the id
        of the preheader of that loop."""
        cfg = context.cfg
        loop_info = compute_loop_info(cfg)
        liveness = LivenessAnalysis(cfg)
        liveness.analyze()
        hoisted: dict[str, list[Allocation]] = {}
        for block in cfg.reverse_postorder():
            for statement in block.statements:
                loop = loop_info.get_loop_for_stmt(statement)
                if not isinstance(statement, Allocation) or loop is None:
                    continue
                tns = statement.tns
                # In a backward analysis the output state holds at the start of
                # the block, and the input state at its end.
                if tns in liveness.output_states.get(loop.header.id, {}):
                    continue
                writes = [
                    other
                    for member in loop.blocks
                    for other in member.statements
                    if tns in get_definitions_in_stmt(other)
                ]
                if tns in liveness.input_states[block.id] and len(writes) > 1:
                    continue
                if all(_is_invariant(arg, loop) for arg in statement.args):
                    preheader = _preheader(loop)
                    hoisted.setdefault(preheader.id, []).append(statement)
        return hoisted
