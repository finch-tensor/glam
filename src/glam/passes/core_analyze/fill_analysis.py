"""Fill analysis for the Glam IR.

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
from typing import Any

from finch.algebra import AbstractFill, DynamicFill, StaticFill, Tensor
from finch.symbolic.dataflow import DataFlowAnalysis

from ...ir.einsum_properties import block_arguments, statement_fill
from ...ir.core_nodes import Alias, Call, Einsum, Function, Literal, Node
from ...ir.glam_op import is_eager_einsum
from ..cfg_builder import StructuredCFG
from ..passes import Pass, PassContext
from .reduction_init_analysis import ReductionInitAnalysis
from .liveness_analysis import LivenessAnalysisPass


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
    """Forward analysis of the fill carried by each alias.

    live_out holds the result of LivenessAnalysisPass, and block_inits that
    of ReductionInitAnalysis, which has an entry for each kernel block.
    """

    def __init__(
        self,
        cfg: StructuredCFG,
        bindings: Mapping[Alias, Tensor],
        live_out: Mapping[str, frozenset[Alias]],
        block_inits: Mapping[str, tuple[Any, ...]],
    ):
        super().__init__(cfg)
        self.live_out = live_out
        self.block_inits = block_inits
        # transfer is given the statements of a block rather than the block,
        # so the block is found from its list of statements.
        self.block_ids = {
            id(block.statements): block.id for block in cfg.blocks.values()
        }
        self.initial_state: dict[Alias, FillState] = defaultdict(
            UnknownFill,
            {alias: tensor.ftype.fill_value for alias, tensor in bindings.items()},
        )
        # Fills for the arguments of kernel blocks, keyed by block id
        self.block_arg_fill_dict: dict[str, dict[Alias, FillState]] = {}
        # Fills for the results of eager Einsums, keyed by the id of their block
        self.eager_fill_dict: dict[str, FillState] = {}

    def transfer(self, stmts: list[Node], state: dict[Alias, FillState]) -> dict[Alias, FillState]:
        current = self.initial_state.copy() if not state else state.copy()
        key = self.block_ids.get(id(stmts))
        if key in self.block_inits:
            # The basic block is a kernel block.
            produces = self.live_out[key]
            self.block_arg_fill_dict[key] = {
                alias: current[alias]
                for alias in block_arguments(stmts, produces)
                if alias in current
            }
            fills = dict(current)
            inits = self.block_inits[key]
            for body, init in zip(stmts, inits, strict=True):
                fills[body.tns] = statement_fill(body, init, fills)
            for alias in produces:
                current[alias] = self._join_fill(
                    current.get(alias, UnknownFill()), fills[alias]
                )
            return current
        for statement in stmts:
            match statement:
                case Einsum(_, alias, _, Call(Literal(op), args)) if is_eager_einsum(
                    statement
                ):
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
                    if key is not None:
                        self.eager_fill_dict[key] = current[alias]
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

    def stmt_str(self, stmt: Node, state: dict[Alias, FillState]) -> str:
        return f"Fill state: {state} | Stmt: {stmt}"

    def analyze(self) -> None:
        super().analyze()

        self.block_arg_fill_dict.clear()
        self.eager_fill_dict.clear()
        for block in self.cfg.blocks.values():
            self.transfer(block.statements, self.input_states[block.id])

        # A tensor bound to an alias flows between blocks compiled at
        # different program points, so each block argument uses the join of
        # the fills its alias has at every block that reads it.
        alias_fills: dict[Alias, FillState] = {}
        for block_fills in self.block_arg_fill_dict.values():
            for alias, fill in block_fills.items():
                alias_fills[alias] = self._join_fill(
                    alias_fills.get(alias, UnknownFill()), fill
                )
        for block_fills in self.block_arg_fill_dict.values():
            for alias in block_fills:
                block_fills[alias] = alias_fills[alias]


@dataclass
class FillAnalysisResult:
    # Fills of each kernel block's arguments, keyed by the block's id.
    block_arg_fills: dict[str, dict[Alias, FillState]]
    # Fill of each eager Einsum's result, keyed by the id of its block.
    eager_fills: dict[str, FillState]


class FillAnalysisPass(Pass[Function]):
    """Pass that computes the fills of each kernel block's arguments and of
    each eager Einsum's result. LivenessAnalysisPass and
    ReductionInitAnalysis must run first."""

    def run(self, program: Function, context: PassContext) -> Function:
        if context.args is None:
            raise ValueError("FillAnalysisPass needs runtime arguments")
        analysis = FillAnalysis(
            context.cfg,
            dict(zip(program.args, context.args, strict=True)),
            context.get_result(LivenessAnalysisPass),
            context.get_result(ReductionInitAnalysis),
        )
        analysis.analyze()
        context.set_result(
            self,
            FillAnalysisResult(
                analysis.block_arg_fill_dict, analysis.eager_fill_dict
            ),
        )
        return program
