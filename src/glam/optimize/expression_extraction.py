from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import PostWalk, Rewrite, gensym
from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ..analyze.cfg_builder import glam_build_cfg
from ..nodes import (
    Access,
    Alias,
    Body,
    Einsum,
    Expression,
    ForLoop,
    Function,
    IfElse,
    Literal,
    Node,
    While,
)


class ExpressionExtraction:
    """Materialize branch and loop predicates into scalar CFG values."""

    def _fresh_alias(self) -> Alias:
        return Alias(gensym("condition"))

    def _condition_expressions(self, node: Node) -> dict[int, Expression]:
        conditions: dict[int, Expression] = {}

        def record(current):
            match current:
                case While(cond, bodies):
                    conditions[id(cond)] = cond
                    visit(Body(bodies))
                case IfElse(cond, if_bodies, else_bodies):
                    conditions[id(cond)] = cond
                    visit(Body(if_bodies))
                    visit(Body(else_bodies))
                case ForLoop(_, _, bodies):
                    visit(Body(bodies))
                case _:
                    pass
            return None

        def visit(current: Node) -> None:
            Rewrite(PostWalk(record))(current)

        visit(node)
        return conditions

    def _replace_condition(
        self, block: BasicBlock, condition: Expression, scalar: Access
    ) -> None:
        for index, statement in enumerate(block.statements):
            if statement is condition:
                block.statements[index] = scalar
                return
        raise ValueError("Condition expression was not found in its CFG block")

    @staticmethod
    def _redirect_successor(
        predecessor: BasicBlock, old_successor: BasicBlock, new_successor: BasicBlock
    ) -> None:
        predecessor.successors = [
            new_successor if successor is old_successor else successor
            for successor in predecessor.successors
        ]
        old_successor.predecessors.remove(predecessor)
        if predecessor not in new_successor.predecessors:
            new_successor.predecessors.append(predecessor)

    def _insert_evaluation(
        self, cfg: ControlFlowGraph, condition_block: BasicBlock, condition: Expression
    ) -> None:
        scalar_alias = self._fresh_alias()
        scalar_access = Access(scalar_alias, ())
        evaluation = Einsum(
            op=Literal(ffuncs.overwrite),
            tns=scalar_alias,
            idxs=(),
            arg=condition,
        )
        predecessors = list(condition_block.predecessors)
        if len(predecessors) == 1:
            predecessors[0].add_statement(evaluation)
        elif len(predecessors) > 1:
            evaluation_block = cfg.new_block()
            for predecessor in predecessors:
                self._redirect_successor(predecessor, condition_block, evaluation_block)
            evaluation_block.add_statement(evaluation)
            evaluation_block.add_successor(condition_block)
        else:
            raise ValueError("Condition block has no predecessor")
        self._replace_condition(condition_block, condition, scalar_access)

    def __call__(self, function: Function) -> ControlFlowGraph:
        conditions = self._condition_expressions(function)
        cfg = glam_build_cfg(function)
        for block in list(cfg.blocks.values()):
            for statement in list(block.statements):
                condition = conditions.get(id(statement))
                if condition is not None:
                    self._insert_evaluation(cfg, block, condition)
        return cfg
