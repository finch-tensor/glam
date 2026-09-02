from __future__ import annotations

from dataclasses import dataclass

from finch.symbolic import PostWalk, Rewrite
from finch.symbolic.dataflow import ControlFlowGraph, DataFlowAnalysis

from ..nodes import (
    Assign,
    Call,
    GlamNode,
    GlamStatement,
    Literal,
    NumberedStatement,
    Subscript,
    Variable,
)


@dataclass(frozen=True)
class Definition:
    """
    Metadata representation of a variable definition in the CFG.

    Attributes:
        var: The Variable being defined.
        sid: The statement ID (or -1 if unnumbered/prologue).
        block_id: The basic block ID where the definition occurred.
        stmt: The statement AST node.
    """

    var: Variable
    sid: int
    block_id: str
    stmt: GlamStatement

    def __str__(self) -> str:
        return f"{self.var.name}@{self.block_id}:s{self.sid}"


def get_lhs_variables(stmt: GlamNode) -> set[Variable]:
    """Extract LHS target variable(s) from an assignment statement."""
    match stmt:
        case NumberedStatement(Assign(lhs, _), _) | Assign(lhs, _):
            match lhs:
                case Variable():
                    return {lhs}
                case Subscript(val, _):
                    if isinstance(val, Variable):
                        return {val}
                    var_set: set[Variable] = set()

                    def _gatherer(node: GlamNode) -> GlamNode:
                        if isinstance(node, Variable):
                            var_set.add(node)
                        return node

                    Rewrite(PostWalk(_gatherer))(val)
                    return var_set
                case Call(Literal(val), args) if val is tuple:
                    res: set[Variable] = set()

                    def _gatherer(node: GlamNode) -> GlamNode:
                        if isinstance(node, Variable):
                            res.add(node)
                        return node

                    for arg in args:
                        Rewrite(PostWalk(_gatherer))(arg)
                    return res
                case _:
                    var_set = set()

                    def _gatherer(node: GlamNode) -> GlamNode:
                        if isinstance(node, Variable):
                            var_set.add(node)
                        return node

                    Rewrite(PostWalk(_gatherer))(lhs)
                    return var_set
        case _:
            return set()


class ReachingDefinitionsAnalysis(DataFlowAnalysis):
    """
    Forward dataflow analysis to compute reaching definitions for every basic block.

    State maintains a mapping of Variable -> set[Definition], where each Definition
    records the variable, statement ID, basic block ID where it was defined, and AST node.
    """

    def __init__(self, cfg: ControlFlowGraph) -> None:
        super().__init__(cfg)
        self.stmt_to_block: dict[int, str] = {}
        self.bare_stmt_to_block: dict[int, str] = {}
        for block in cfg.blocks.values():
            for stmt in block.statements:
                if isinstance(stmt, NumberedStatement):
                    self.stmt_to_block[stmt.sid] = block.id
                else:
                    self.bare_stmt_to_block[id(stmt)] = block.id

    def stmt_str(self, stmt: GlamNode, state: dict) -> str:
        items = []
        for v, defs in state.items():
            d_str = ", ".join(str(d) for d in defs)
            items.append(f"{v.name}: {{{d_str}}}")
        joined_items = ", ".join(items)
        return f"ReachingDefs: {{{joined_items}}} | Stmt: {stmt}"

    def transfer(self, stmts: list[GlamNode], state: dict) -> dict:
        new_state: dict[Variable, set[Definition]] = {
            k: set(v) for k, v in state.items()
        }
        for stmt in stmts:
            match stmt:
                case NumberedStatement(Assign(lhs, _rhs), sid):
                    lhs_vars = get_lhs_variables(stmt)
                    block_id = self.stmt_to_block.get(sid, "")
                    for v in lhs_vars:
                        new_def = Definition(
                            var=v, sid=sid, block_id=block_id, stmt=stmt.stmt
                        )
                        new_state[v] = {new_def}
                case Assign(lhs, _rhs):
                    lhs_vars = get_lhs_variables(stmt)
                    block_id = self.bare_stmt_to_block.get(id(stmt), "")
                    for v in lhs_vars:
                        new_def = Definition(
                            var=v, sid=-1, block_id=block_id, stmt=stmt
                        )
                        new_state[v] = {new_def}
                case _:
                    pass
        return new_state

    def join(self, state_1: dict, state_2: dict) -> dict:
        res: dict[Variable, set[Definition]] = {}
        all_keys = set(state_1.keys()) | set(state_2.keys())
        for k in all_keys:
            res[k] = set(state_1.get(k, set())) | set(state_2.get(k, set()))
        return res

    def direction(self) -> str:
        return "forward"
