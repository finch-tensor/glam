from __future__ import annotations

from finch.symbolic.dataflow import DataFlowAnalysis

from ...ir.core_nodes import (
    Access,
    Alias,
    Call,
    CustomConstructor,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IndexAssign,
    Allocation,
    Node,
    Return,
)
from ..passes import Pass, GlamPassContext


def get_variables_in_expr(expression: Expression) -> set[Alias]:
    """Return the tensor aliases read by an expression."""
    match expression:
        case Access(tns, idxs):
            return {tns} | {
                variable for index in idxs for variable in get_variables_in_expr(index)
            }
        case Call(_, args):
            return {
                variable for arg in args for variable in get_variables_in_expr(arg)
            }
        case Alias():
            return {expression}
        case _:
            return set()


def get_variables_in_stmt(statement: Node) -> set[Alias]:
    """Return the tensor aliases read by a CFG statement."""
    match statement:
        case Einsum(_, tns, _, arg) if statement.is_inplace or statement.is_tensor_value_init:
            return {tns} | get_variables_in_expr(arg)
        case Einsum(_, _, _, arg):
            return get_variables_in_expr(arg)
        case Allocation(_, args):
            return {variable for arg in args for variable in get_variables_in_expr(arg)}
        case IndexAssign(tns, idxs, val):
            return {tns} | {
                variable for arg in (*idxs, val) for variable in get_variables_in_expr(arg)
            }
        case Return(args):
            return set(args)
        # A fixpoint loop compares its tensors on entry and after each
        # iteration, both at its header.
        case FixpointLoop(tnss, _):
            return set(tnss)
        case CustomConstructor(_, _, args):
            return {variable for arg in args for variable in get_variables_in_expr(arg)}
        case Expression():
            return get_variables_in_expr(statement)
        case _:
            return set()


def get_definitions_in_stmt(statement: Node) -> set[Alias]:
    """Return the tensor aliases defined by a CFG statement."""
    match statement:
        case (
            Einsum(_, tns, _, _)
            | Allocation(tns, _)
            | IndexAssign(tns, _, _)
            | CustomConstructor(tns, _, _)
        ):
            return {tns}
        case _:
            return set()


class LivenessAnalysis(DataFlowAnalysis):
    """Backward dataflow analysis that computes live tensor aliases."""

    def stmt_str(self, stmt: Node, state: dict[Alias, bool]) -> str:
        variables = ", ".join(str(variable) for variable in state)
        return f"Live vars: {{{variables}}} | Stmt: {stmt}"

    def transfer(
        self, stmts: list[Node], state: dict[Alias, bool]
    ) -> dict[Alias, bool]:
        live = state.copy()
        for statement in reversed(stmts):
            for variable in get_definitions_in_stmt(statement):
                live.pop(variable, None)
            live.update({variable: True for variable in get_variables_in_stmt(statement)})
        return live

    def join(
        self, state_1: dict[Alias, bool], state_2: dict[Alias, bool]
    ) -> dict[Alias, bool]:
        return state_1 | state_2

    def direction(self) -> str:
        return "backward"


class LivenessAnalysisPass(Pass[Function]):
    """Pass that computes the aliases live on exit from each basic block, keyed
    by the block's id."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        analysis = LivenessAnalysis(context.cfg)
        analysis.analyze()

        # In a backward analysis the input state holds at the end of the block.
        context.set_result(
            self,
            {
                block.id: frozenset(analysis.input_states[block.id])
                for block in context.cfg.blocks.values()
            },
        )
        return program
