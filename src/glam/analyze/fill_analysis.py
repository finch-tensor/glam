"""Whole-program tensor-fill analysis for GLAM.

The analysis is intentionally about tensor fills, rather than GLAM literals.
Literals are raw IR values; a literal-derived tensor fill is static until a
runtime-dependent operation or a control-flow join proves otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from finch.algebra import DynamicFill, StaticFill, Tensor, apply_fill, ffuncs, init_value
from finch.symbolic import PostWalk, Rewrite
from finch.symbolic.dataflow import DataFlowAnalysis

from ..ir.nodes import Access, Alias, Call, Einsum, Expression, Literal, Node
from ..ir.op import infer_fill
from ..ir.metadata import FILL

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
        if left is not None and right is not None and left == right:
            return left
        fill = left if left is not None else right
        if fill is None:
            raise ValueError("cannot join two absent fill states")
        return DynamicFill(fill.value, fill.ftype)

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

    def transfer(self, stmts: list[Node], state: dict[Alias, FillState]) -> dict[Alias, FillState]:
        # ENTRY has no predecessors. Its empty state represents the function
        # argument environment, not an environment with no known aliases.
        current = self.initial_state.copy() if not state else state.copy()
        for statement in stmts:
            if isinstance(statement, Einsum):
                fill = self._einsum_fill(statement, current)
                current[statement.tns] = fill
                self.statement_fills[id(statement)] = fill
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

    def fills_after_block(self, block) -> dict[Alias, FillState]:
        state = self.initial_state.copy() if not self.input_states[block.id] else self.input_states[block.id].copy()
        for statement in block.statements:
            if isinstance(statement, Einsum):
                state[statement.tns] = self._einsum_fill(statement, state)
        return state

    def required_fills_after_block(self, block) -> dict[Alias, FillState]:
        """Return the finalized fill state required by all outgoing CFG edges.

        A block-local definition can be static on its first execution but still
        need a dynamic representation at a loop header because its back-edge
        changes the fill. Annotations must use this edge state, not the local
        transfer result.
        """
        if not block.successors:
            return self.output_states[block.id]
        states = [self.input_states[successor.id] for successor in block.successors]
        required = states[0].copy()
        for state in states[1:]:
            required = self.join(required, state)
        return required


class FillMetadataAnnotation:
    """Attach final, edge-aware fill facts to IR definitions with a rewrite."""

    def __init__(self, cfg, analysis: FillAnalysis):
        self.analysis = analysis
        self.blocks_by_statement = {
            id(statement): block
            for block in cfg.blocks.values()
            for statement in block.statements
        }

    def __call__(self, function):
        def annotate(node):
            if not isinstance(node, Einsum):
                return None
            block = self.blocks_by_statement[id(node)]
            fill = self.analysis.required_fills_after_block(block).get(node.tns)
            if fill is None:
                return None
            metadata = tuple(item for item in node.metadata if item[0] != FILL)
            return replace(node, metadata=(*metadata, (FILL, fill)))

        return Rewrite(PostWalk(annotate))(function)
