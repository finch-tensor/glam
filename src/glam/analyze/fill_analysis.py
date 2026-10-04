"""Whole-program tensor-fill analysis for GLAM.

The analysis is intentionally about tensor fills, rather than GLAM literals.
Literals are raw IR values; a literal-derived tensor fill is static until a
runtime-dependent operation or a control-flow join proves otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from finch.algebra import (
    DynamicFill,
    StaticFill,
    Tensor,
    apply_fill,
    as_fill,
    ffuncs,
    init_value,
)
from finch.finch_logic import Alias as LogicAlias
from finch.finch_logic import Plan, Produces, Query, Table
from finch.finch_logic.nodes import merge_fill_value, reduce_fill_value
from finch.symbolic import PostOrderDFS
from finch.symbolic.dataflow import DataFlowAnalysis

from ..ir.nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    Literal,
    Node,
    OpaqueFinchLogicPlan,
)
from ..ir.op import infer_fill

FillState = StaticFill | DynamicFill


class FillAnalysis(DataFlowAnalysis):
    """Forward must-analysis of the fill carried by each GLAM alias."""

    def __init__(self, cfg, bindings: Mapping[Alias, Tensor]):
        super().__init__(cfg)
        self.initial_state: dict[Alias, FillState] = {
            alias: tensor.ftype.fill_value for alias, tensor in bindings.items()
        }
        self.statement_fills: dict[int, FillState] = {}

    @staticmethod
    def _dynamic(fill: FillState) -> DynamicFill:
        return DynamicFill(fill.value, fill.ftype)

    @staticmethod
    def _join_fill(left: FillState | None, right: FillState | None) -> FillState:
        if left is None:
            assert right is not None
            return right
        if right is None:
            return left
        if left == right:
            return left
        return DynamicFill(left.value, left.ftype)

    def _expression_fill(self, expression: Expression, state: dict[Alias, FillState]) -> FillState:
        match expression:
            case Literal(value):
                return StaticFill(value)
            case Access(alias, _):
                try:
                    return state[alias]
                except KeyError as error:
                    raise NameError(f"No fill state for {alias.name}") from error
            case Call(Literal(op), args):
                fills = tuple(self._expression_fill(arg, state) for arg in args)
                return infer_fill(op, fills)
            case _:
                raise NotImplementedError(f"Cannot infer fill for {type(expression).__name__}")

    def _einsum_fill(self, statement: Einsum, state: dict[Alias, FillState]) -> FillState:
        fill = self._expression_fill(statement.arg, state)
        output_fields = set(statement.idxs)
        reduction = statement.arg.get_idxs() - output_fields
        if not reduction:
            return fill
        if statement.op.val is ffuncs.overwrite:
            raise ValueError("overwrite Einsums cannot reduce over indices")
        init = StaticFill(init_value(statement.op.val.ftype, fill.ftype))
        if isinstance(fill, StaticFill):
            return StaticFill(statement.op.val(init.value, fill.value))
        return apply_fill(statement.op.val, init, fill)

    @staticmethod
    def _plan_fills(plan: Plan, state: dict[Alias, FillState]) -> dict[Alias, FillState]:
        """Return the fills of the aliases a Finch Logic plan produces."""
        # Plan.infer_fill_value treats aliases as single-assignment, but GLAM
        # plans reassign loop-carried aliases, so evaluate queries in order.
        fills = {LogicAlias(alias.name): fill for alias, fill in state.items()}
        produced: tuple[LogicAlias, ...] = ()
        for body in plan.bodies:
            match body:
                case Query(Table(alias, _), rhs):
                    fills[alias] = as_fill(
                        rhs.valmap(merge_fill_value, reduce_fill_value, fills)
                    )
                case Produces(args):
                    produced = args
        return {Alias(alias.name): fills[alias] for alias in produced}

    @staticmethod
    def _plan_arguments(plan: Plan) -> tuple[Alias, ...]:
        """Return the aliases a Finch Logic plan reads before defining them."""
        defined: set[LogicAlias] = set()
        arguments: dict[LogicAlias, None] = {}
        for body in plan.bodies:
            match body:
                case Query(Table(alias, _), rhs):
                    for node in PostOrderDFS(rhs):
                        if isinstance(node, Table) and node.tns not in defined:
                            arguments.setdefault(node.tns)
                    defined.add(alias)
                case Produces(args):
                    for alias in args:
                        if alias not in defined:
                            arguments.setdefault(alias)
        return tuple(Alias(alias.name) for alias in arguments)

    def _transfer_statement(
        self, statement: Node, current: dict[Alias, FillState]
    ) -> None:
        match statement:
            case Einsum():
                fill = self._einsum_fill(statement, current)
                current[statement.tns] = fill
                self.statement_fills[id(statement)] = fill
            case OpaqueFinchLogicPlan(plan):
                current.update(self._plan_fills(plan, current))

    def _block_start(self, block) -> dict[Alias, FillState]:
        # ENTRY has no predecessors. Its empty state represents the function
        # argument environment, not an environment with no known aliases.
        state = self.input_states[block.id]
        return self.initial_state.copy() if not state else state.copy()

    def transfer(self, stmts: list[Node], state: dict[Alias, FillState]) -> dict[Alias, FillState]:
        current = self.initial_state.copy() if not state else state.copy()
        for statement in stmts:
            self._transfer_statement(statement, current)
        return current

    def join(
        self, state_1: dict[Alias, FillState], state_2: dict[Alias, FillState]
    ) -> dict[Alias, FillState]:
        return {
            alias: self._join_fill(state_1.get(alias), state_2.get(alias))
            for alias in state_1.keys() | state_2.keys()
        }

    def direction(self) -> str:
        return "forward"

    def stmt_str(self, stmt: Node, state: dict[Alias, FillState]) -> str:
        return f"Fill state: {state} | Stmt: {stmt}"

    def analyze(self) -> None:
        super().analyze()
        # Recompute from stabilized block-entry states so annotations do not
        # depend on the last work-list iteration that happened to visit a block.
        self.statement_fills.clear()
        for block in self.cfg.blocks.values():
            self.transfer(block.statements, self.input_states[block.id])

    def fill_after(self, statement: Einsum) -> FillState:
        return self.statement_fills[id(statement)]

    def plan_argument_fills(self) -> dict[int, dict[Alias, FillState]]:
        """Return, for each Finch Logic plan, the fills of its arguments.

        The fills are the analysis state where the plan starts executing, so
        loop-carried arguments reflect the join over every incoming CFG edge.
        Results are keyed by ``id(opaque_plan.plan)``.
        """
        fills: dict[int, dict[Alias, FillState]] = {}
        for block in self.cfg.blocks.values():
            current = self._block_start(block)
            for statement in block.statements:
                if isinstance(statement, OpaqueFinchLogicPlan):
                    fills[id(statement.plan)] = {
                        alias: current[alias]
                        for alias in self._plan_arguments(statement.plan)
                        if alias in current
                    }
                self._transfer_statement(statement, current)
        return fills
