from __future__ import annotations

from finch.symbolic import PostWalk, Rewrite
from finch.symbolic.dataflow import DataFlowAnalysis

from ..nodes import (
    Assign,
    Call,
    GlamNode,
    NumberedStatement,
    Subscript,
    Variable,
)


def get_variables_in_stmt(stmt: GlamNode) -> set[Variable]:
    """Gather all Variable nodes within an AST node."""
    var_set: set[Variable] = set()

    def _var_gatherer(node: GlamNode) -> GlamNode:
        match node:
            case Variable() as var:
                var_set.add(var)
                return node
            case node:
                return node

    Rewrite(PostWalk(_var_gatherer))(stmt)
    return var_set


class LivenessAnalysis(DataFlowAnalysis):
    """
    Backward dataflow analysis to compute live variables at each program point.
    """

    def stmt_str(self, stmt: GlamNode, state: dict) -> str:
        str_state = ", ".join(f"{var}" for var in state)
        return f"Live vars: {{{str_state}}} | Stmt: {stmt}"

    def transfer(self, stmts: list[GlamNode], state: dict) -> dict:
        # Walk through the statements in reverse to compute liveness
        new_state = state.copy()
        for stmt in reversed(stmts):
            match stmt:
                case NumberedStatement(Assign(lhs, rhs), _) | Assign(lhs, rhs):
                    if isinstance(lhs, Variable):
                        if lhs in new_state:
                            del new_state[lhs]
                    elif isinstance(lhs, Subscript):
                        for var in get_variables_in_stmt(lhs):
                            new_state[var] = True
                    elif isinstance(lhs, Call):  # Tuple unpack
                        for var in get_variables_in_stmt(lhs):
                            if var in new_state:
                                del new_state[var]
                    for var in get_variables_in_stmt(rhs):
                        new_state[var] = True
                case stmt:
                    for var in get_variables_in_stmt(stmt):
                        new_state[var] = True
        return new_state

    def join(self, state_1: dict, state_2: dict) -> dict:
        return state_1 | state_2

    def direction(self) -> str:
        return "backward"
