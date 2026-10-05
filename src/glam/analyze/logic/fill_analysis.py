"""Whole-program tensor-fill analysis for the Logic IR.

The analysis is intentionally about tensor fills, rather than literals.
Literals are raw IR values; a literal-derived tensor fill is static until a
runtime-dependent operation or a control-flow join proves otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping

from finch.algebra import DynamicFill, StaticFill, Tensor, as_fill
from finch.finch_logic.nodes import merge_fill_value, reduce_fill_value
from finch.symbolic import PostOrderDFS
from finch.symbolic.dataflow import DataFlowAnalysis

from ...ir.glam_op import EagerOnlyOp, infer_fill
from ...ir.logic_nodes import (
    Alias,
    Function,
    Literal,
    LogicExpression,
    LogicNode,
    MapJoin,
    Plan,
    Produces,
    Query,
    Table,
)

from ...passes import Pass, PassContext
from .cfg_builder import logic_build_cfg

FillState = StaticFill | DynamicFill


class FillAnalysis(DataFlowAnalysis):
    """Forward must-analysis of the fill carried by each Logic IR alias."""

    def __init__(self, cfg, bindings: Mapping[Alias, Tensor]):
        super().__init__(cfg)
        self.initial_state: dict[Alias, FillState] = {
            alias: tensor.ftype.fill_value for alias, tensor in bindings.items()
        }
        # Fill states immediately before and after each Plan or eager Query,
        # keyed by ``id(statement)``.
        self.fills_before: dict[int, dict[Alias, FillState]] = {}
        self.fills_after: dict[int, dict[Alias, FillState]] = {}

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

    def _eager_fill(
        self, expression: LogicExpression, state: dict[Alias, FillState]
    ) -> FillState:
        match expression:
            case Literal(value):
                return StaticFill(value)
            case Table(Alias() as alias, _):
                try:
                    return state[alias]
                except KeyError as error:
                    raise NameError(f"No fill state for {alias.name}") from error
            case MapJoin(Literal(op), args):
                fills = tuple(self._eager_fill(arg, state) for arg in args)
                return infer_fill(op, fills)
            case _:
                raise NotImplementedError(f"Cannot infer fill for {type(expression).__name__}")

    @staticmethod
    def _plan_fills(plan: Plan, state: dict[Alias, FillState]) -> dict[Alias, FillState]:
        """Return the fills of the aliases a Finch Logic plan produces."""
        # Plan.infer_fill_value treats aliases as single-assignment, but GLAM
        # plans reassign loop-carried aliases, so evaluate queries in order.
        fills = dict(state)
        produced: tuple[Alias, ...] = ()
        for body in plan.bodies:
            match body:
                case Query(Table(alias, _), rhs):
                    fills[alias] = as_fill(
                        rhs.valmap(merge_fill_value, reduce_fill_value, fills)
                    )
                case Produces(args):
                    produced = args
        return {alias: fills[alias] for alias in produced}

    @staticmethod
    def plan_arguments(plan: Plan) -> tuple[Alias, ...]:
        """Return the aliases a Finch Logic plan reads before defining them."""
        defined: set[Alias] = set()
        arguments: dict[Alias, None] = {}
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
        return tuple(arguments)

    def _transfer_statement(self, statement: LogicNode, current: dict[Alias, FillState]) -> None:
        match statement:
            case Plan():
                current.update(self._plan_fills(statement, current))
            case Query(Table(alias, _), MapJoin(Literal(EagerOnlyOp()))):
                current[alias] = self._eager_fill(statement.rhs, current)

    def _block_start(self, block) -> dict[Alias, FillState]:
        # ENTRY has no predecessors. Its empty state represents the function
        # argument environment, not an environment with no known aliases.
        state = self.input_states[block.id]
        return self.initial_state.copy() if not state else state.copy()

    def transfer(self, stmts: list[LogicNode], state: dict[Alias, FillState]) -> dict[Alias, FillState]:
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

    def stmt_str(self, stmt: LogicNode, state: dict[Alias, FillState]) -> str:
        return f"Fill state: {state} | Stmt: {stmt}"

    def analyze(self) -> None:
        super().analyze()
        # Record per-statement states from the stabilized block-entry states,
        # so they do not depend on the last work-list iteration over a block.
        self.fills_before.clear()
        self.fills_after.clear()
        for block in self.cfg.blocks.values():
            current = self._block_start(block)
            for statement in block.statements:
                if not isinstance(statement, Plan | Query):
                    continue
                self.fills_before[id(statement)] = dict(current)
                self._transfer_statement(statement, current)
                self.fills_after[id(statement)] = dict(current)

    def fill_after(self, statement: Plan | Query, alias: Alias) -> FillState:
        """Return the fill of ``alias`` once ``statement`` has executed."""
        return self.fills_after[id(statement)][alias]

    def plan_argument_fills(self) -> dict[int, dict[Alias, FillState]]:
        """Return, for each Finch Logic plan, the fills of its arguments.

        The fills are the analysis state where the plan starts executing, so
        loop-carried arguments reflect the join over every incoming CFG edge.
        Results are keyed by ``id(plan)``.
        """
        fills: dict[int, dict[Alias, FillState]] = {}
        for block in self.cfg.blocks.values():
            for statement in block.statements:
                if isinstance(statement, Plan):
                    before = self.fills_before[id(statement)]
                    fills[id(statement)] = {
                        alias: before[alias]
                        for alias in self.plan_arguments(statement)
                        if alias in before
                    }
        return fills


class FillAnalysisPass(Pass[Function]):
    """Pass that computes the fills of each plan's arguments.

    The result is ``FillAnalysis.plan_argument_fills()`` for the runtime
    arguments in the context.
    """

    def run(self, program: Function, context: PassContext) -> Function:
        if context.args is None:
            raise ValueError("FillAnalysisPass needs runtime arguments")
        analysis = FillAnalysis(
            logic_build_cfg(program),
            dict(zip(program.args, context.args, strict=True)),
        )
        analysis.analyze()
        context.set_result(self, analysis.plan_argument_fills())
        return program
