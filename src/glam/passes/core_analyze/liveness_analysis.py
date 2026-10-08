from __future__ import annotations

from finch.symbolic.dataflow import DataFlowAnalysis

from ...ir.glam_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    EinsumBlock,
    Expression,
    Function,
    InplaceEinsum,
    Node,
    Return,
)
from ...ir.einsum_properties import block_arguments
from ..cfg_builder import glam_build_cfg
from ..passes import Pass, PassContext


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
        case _:
            return set()


def get_variables_in_stmt(statement: Node) -> set[Alias]:
    """Return the tensor aliases read by a CFG statement."""
    match statement:
        case Einsum(_, _, _, arg):
            return get_variables_in_expr(arg)
        case InplaceEinsum(_, tns, _, arg):
            return {tns} | get_variables_in_expr(arg)
        case EinsumBlock():
            return set(block_arguments(statement))
        case Return(args):
            return set(args)
        case Expression():
            return get_variables_in_expr(statement)
        case _:
            return set()


def get_definitions_in_stmt(statement: Node) -> set[Alias]:
    """Return the tensor aliases defined by a CFG statement."""
    match statement:
        case Einsum(_, tns, _, _) | InplaceEinsum(_, tns, _, _):
            return {tns}
        case EinsumBlock(bodies, _):
            return {body.tns for body in bodies}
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
    """Pass that computes the aliases live on exit from each basic block."""

    def run(self, program: Function, context: PassContext) -> Function:
        cfg = glam_build_cfg(program)
        analysis = LivenessAnalysis(cfg)
        analysis.analyze()

        # In a backward analysis the input state holds at the end of the block.
        context.set_result(
            self,
            {
                # The first statement is a reliable identifier for a block since
                # blocks get recreated but their contents are unchanged. 
                id(block.statements[0]): frozenset(analysis.input_states[block.id])
                for block in cfg.blocks.values()
                if block.statements
            },
        )
        return program
