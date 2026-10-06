r"""Fill analysis for the Logic IR.

                   UnknownFill (⊤)
                /    /     |     \     \
     Static(-inf) ... Static(0) ... Static(+inf)
                \    \     |     /     /
                   DynamicFill (⊥)

  Meet (⊓), going down when paths merge:
  - UnknownFill ⊓ x = x
  - StaticFill(a) ⊓ StaticFill(a) = StaticFill(a)
  - StaticFill(a) ⊓ StaticFill(b) = DynamicFill when a ≠ b
  - DynamicFill ⊓ x = DynamicFill
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from finch.algebra import AbstractFill, DynamicFill, StaticFill, Tensor, as_fill
from finch.finch_logic.nodes import merge_fill_value, reduce_fill_value
from finch.symbolic.dataflow import DataFlowAnalysis

from ...ir.logic_nodes import (
    Alias,
    EagerQuery,
    Function,
    Literal,
    LogicNode,
    Plan,
    Produces,
    Query,
    QueryInto,
    Table,
    plan_arguments,
)

from ..passes import Pass, PassContext
from ..cfg_builder import logic_build_cfg


class UnknownFill(AbstractFill):
    """The top of the fill lattice: no fill has been inferred yet."""

    @property
    def ftype(self):
        raise ValueError("UnknownFill has no ftype")

    @property
    def value(self):
        raise ValueError("UnknownFill has no value")

    def __eq__(self, other):
        return isinstance(other, UnknownFill)

    def __hash__(self):
        return hash(UnknownFill)

    def __repr__(self):
        return "UnknownFill()"


FillState = UnknownFill | StaticFill | DynamicFill


class FillAnalysis(DataFlowAnalysis):
    """Forward analysis of the fill carried by each Logic IR alias."""

    def __init__(self, cfg, bindings: Mapping[Alias, Tensor]):
        super().__init__(cfg)
        self.initial_state: dict[Alias, FillState] = defaultdict(
            UnknownFill,
            {alias: tensor.ftype.fill_value for alias, tensor in bindings.items()},
        )
        # Fills for logic plan arguments
        self.logic_plan_arg_fill_dict: dict[int, dict[Alias, FillState]] = {}
        # Fills for the results of eager queries
        self.eager_fill_dict: dict[int, FillState] = {}

    def transfer(self, stmts: list[LogicNode], state: dict[Alias, FillState]) -> dict[Alias, FillState]:
        current = self.initial_state.copy() if not state else state.copy()
        for statement in stmts:
            match statement:
                case Plan(bodies):
                    # Glam doesn't reuse the finch-tensor Plan.infer_fills()
                    # because it doesn't support a binding with a prior
                    # fill being computed to have a new fill inside the plan.
                    self.logic_plan_arg_fill_dict[id(statement)] = {
                        alias: current[alias]
                        for alias in plan_arguments(statement)
                        if alias in current
                    }
                    fills = dict(current)
                    for body in bodies:
                        match body:
                            case Query(Table(alias, _), rhs):
                                fills[alias] = as_fill(
                                    rhs.valmap(merge_fill_value, reduce_fill_value, fills)
                                )
                            case QueryInto(Table(alias, _), _, _):
                                rhs = body.as_query().rhs
                                fills[alias] = as_fill(
                                    rhs.valmap(merge_fill_value, reduce_fill_value, fills)
                                )
                            case Produces(args):
                                for alias in args:
                                    current[alias] = self._join_fill(
                                        current.get(alias, UnknownFill()), fills[alias]
                                    )
                case EagerQuery(Table(alias, _), Literal(op), args):
                    arg_fills = tuple(
                        StaticFill(arg.val)
                        if isinstance(arg, Literal)
                        else current.get(arg.tns, UnknownFill())
                        for arg in args
                    )
                    current[alias] = self._join_fill(
                        current.get(alias, UnknownFill()),
                        op.infer_fill_value_from_args(arg_fills),
                    )
                    self.eager_fill_dict[id(statement)] = current[alias]
        return current

    @staticmethod
    def _join_fill(left: FillState, right: FillState) -> FillState:
        if isinstance(left, UnknownFill):
            return right
        if isinstance(right, UnknownFill) or left == right:
            return left
        return DynamicFill(left.value, left.ftype)

    def join(
        self, state_1: dict[Alias, FillState], state_2: dict[Alias, FillState]
    ) -> dict[Alias, FillState]:
        joined: dict[Alias, FillState] = defaultdict(UnknownFill)
        for alias in state_1.keys() | state_2.keys():
            joined[alias] = self._join_fill(
                state_1.get(alias, UnknownFill()), state_2.get(alias, UnknownFill())
            )
        return joined

    def direction(self) -> str:
        return "forward"

    def stmt_str(self, stmt: LogicNode, state: dict[Alias, FillState]) -> str:
        return f"Fill state: {state} | Stmt: {stmt}"

    def analyze(self) -> None:
        super().analyze()

        self.logic_plan_arg_fill_dict.clear()
        self.eager_fill_dict.clear()
        for block in self.cfg.blocks.values():
            self.transfer(block.statements, self.input_states[block.id])

        # A tensor bound to an alias flows between plans compiled at different
        # program points, so each plan argument uses the join of the fills its
        # alias has at every plan that reads it.
        alias_fills: dict[Alias, FillState] = {}
        for plan_fills in self.logic_plan_arg_fill_dict.values():
            for alias, fill in plan_fills.items():
                alias_fills[alias] = self._join_fill(
                    alias_fills.get(alias, UnknownFill()), fill
                )
        for plan_fills in self.logic_plan_arg_fill_dict.values():
            for alias in plan_fills:
                plan_fills[alias] = alias_fills[alias]


@dataclass
class FillAnalysisResult:
    # Fills of each plan's arguments, keyed by the plan's id.
    plan_arg_fills: dict[int, dict[Alias, FillState]]
    # Fill of each eager query's result, keyed by the eager query's id.
    eager_fills: dict[int, FillState]


class FillAnalysisPass(Pass[Function]):
    """Pass that computes the fills of each plan's arguments and of each
    eager query's result."""

    def run(self, program: Function, context: PassContext) -> Function:
        if context.args is None:
            raise ValueError("FillAnalysisPass needs runtime arguments")
        analysis = FillAnalysis(
            logic_build_cfg(program),
            dict(zip(program.args, context.args, strict=True)),
        )
        analysis.analyze()
        context.set_result(
            self,
            FillAnalysisResult(
                analysis.logic_plan_arg_fill_dict, analysis.eager_fill_dict
            ),
        )
        return program
