"""Narrow copies to the entries a mask marks as different, e.g.

    active[i] = X_prev[i] != X[i]
    ...
    X_prev[i] = X[i]

becomes X_prev[i] = where(active[i], X[i], X_prev[i]) when neither active,
X_prev nor X is written in between, as X_prev already holds X wherever active
is false. A masked copy only visits the entries active stores, so it costs
the entries which changed rather than all of X while active is sparse.

A forward dataflow analysis finds the masks available at each statement:
those which reach it along every path, with none of the mask and the two
aliases it compares redefined since.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from finch.algebra import ffuncs
from finch.symbolic.dataflow import DataFlowAnalysis
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Einsum,
    Function,
    Literal,
    Node,
    PointwiseCall,
)
from ..core_analyze.liveness_analysis import get_definitions_in_stmt
from ..passes import Pass, GlamPassContext
from ..utils import is_identity_copy

# The masks available at a statement, mapping each mask M to the aliases
# (P, X) it compares, as M[idxs] = P[idxs] != X[idxs].
Masks = dict[Alias, tuple[Alias, Alias]]


def _is_boolean_mask(fmt: FiberTensorFType) -> bool:
    fill = fmt.fill_value.value
    return isinstance(fill, (bool, np.bool_)) and not fill


def compared_aliases(
    statement: Node, formats: Mapping[Alias, FiberTensorFType]
) -> tuple[Alias, Alias] | None:
    """The aliases (P, X) statement compares when it is a mask
    M[idxs] = P[idxs] != X[idxs] of fill false, and None otherwise."""
    match statement:
        case Einsum(
            Literal(op),
            tns,
            idxs,
            PointwiseCall(Literal(ne), (Access(lhs, lhs_idxs), Access(rhs, rhs_idxs))),
        ) if (
            op is ffuncs.overwrite
            and ne is ffuncs.ne
            and not statement.is_store
            and len(set(idxs)) == len(idxs)
            and lhs_idxs == idxs
            and rhs_idxs == idxs
            and tns not in (lhs, rhs)
            and formats[lhs] == formats[rhs]
            and _is_boolean_mask(formats[tns])
        ):
            return lhs, rhs
    return None


def _mask_of(statement: Einsum, masks: Masks) -> Alias | None:
    """The mask of the entries where the copy statement changes its alias."""
    pair = {statement.tns, statement.arg.tns}
    return next((mask for mask, compared in masks.items() if set(compared) == pair), None)


def mask_copy(
    statement: Node, masks: Masks, formats: Mapping[Alias, FiberTensorFType]
) -> Node:
    """statement narrowed to the entries an available mask marks, when it is
    a copy of an alias the mask compares its alias with."""
    if not is_identity_copy(statement, formats):
        return statement
    mask = _mask_of(statement, masks)
    if mask is None:
        return statement
    idxs = statement.idxs
    masked = PointwiseCall(
        Literal(ffuncs.where),
        (Access(mask, idxs), statement.arg, Access(statement.tns, idxs)),
    )
    return Einsum(statement.op, statement.tns, idxs, masked)


def transfer_masks(
    statement: Node, masks: Masks, formats: Mapping[Alias, FiberTensorFType]
) -> Masks:
    """The masks available after statement, given those available before."""
    defined = get_definitions_in_stmt(statement)
    masks = {
        mask: compared
        for mask, compared in masks.items()
        if mask not in defined and not defined & set(compared)
    }
    compared = compared_aliases(statement, formats)
    if compared is not None:
        masks[statement.tns] = compared
    return masks


class AvailableMasksAnalysis(DataFlowAnalysis):
    """Forward dataflow analysis that computes the masks available on entry
    to each basic block."""

    def __init__(self, cfg, formats: Mapping[Alias, FiberTensorFType]):
        self.formats = formats
        super().__init__(cfg)

    def stmt_str(self, stmt: Node, state: Masks) -> str:
        masks = ", ".join(f"{mask} = {p} != {x}" for mask, (p, x) in state.items())
        return f"Masks: {{{masks}}} | Stmt: {stmt}"

    def transfer(self, stmts: list[Node], state: Masks) -> Masks:
        for statement in stmts:
            state = transfer_masks(mask_copy(statement, state, self.formats), state, self.formats)
        return state

    def join(self, state_1: Masks, state_2: Masks) -> Masks:
        return {
            mask: compared
            for mask, compared in state_1.items()
            if state_2.get(mask) == compared
        }

    def direction(self) -> str:
        return "forward"


def _mask_block(
    statements: list[Node], masks: Masks, formats: Mapping[Alias, FiberTensorFType]
) -> list[Node]:
    rewritten = []
    for statement in statements:
        statement = mask_copy(statement, masks, formats)
        masks = transfer_masks(statement, masks, formats)
        rewritten.append(statement)
    return rewritten


class MaskCopies(Pass[Function]):
    """Pass that narrows copies to the entries an available mask marks as
    different."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        formats = context.formats
        analysis = AvailableMasksAnalysis(context.cfg, formats)
        analysis.analyze()
        masked = context.cfg.map_blocks(
            lambda block: _mask_block(
                block.statements, analysis.input_states[block.id], formats
            )
        )
        program = Function(program.name, program.args, Body(masked.rebuild()))
        context.rebuild_cfg(program)
        return program
