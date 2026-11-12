"""Use the intermediate an output is folded from as its active set, e.g.

    D_prev[i] = D[i]
    D_new[j] min= add(D[i], G[i, j])
    D[i] min= D_new[i]
    active[i] = D_prev[i] != D[i]

becomes active[i] = where(D_new[i] != inf, D_prev[i] != D[i], false). An
in-place fold X f= T with f idempotent, and the fill of T the identity of f,
only changes X where T stores an entry, so T marks every entry where X may
differ from what it was before the fold. A comparison P != X, after P is
copied from X and X is then only written by such folds, is then narrowed to
the entries those Ts store, so it only visits them while they are sparse.

A forward dataflow analysis finds the change masks available at each
statement: {P, X} -> Ts when P and X differ only where some T of Ts stores an
entry. A copy P = X, or a copy narrowed by MaskCopies to an available mask of
P != X, makes P equal X, and also equal every Q equal to X. A fold into
either side adds its T, and any other write to P, X or a T drops the masks it
affects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from finch.algebra import ffuncs, is_identity
from finch.symbolic.dataflow import DataFlowAnalysis
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Einsum,
    Expression,
    Function,
    Literal,
    Node,
    PointwiseCall,
)
from ...ir.semirings import IDEMPOTENT_OPS
from ..core_analyze.liveness_analysis import get_definitions_in_stmt
from ..passes import Pass, GlamPassContext
from ..utils import is_identity_copy
from .mask_copies import Masks, transfer_masks

# The change masks available at a statement, mapping {P, X} to Ts when P and
# X differ only where some T of Ts stores an entry.
Changes = dict[frozenset[Alias], tuple[Alias, ...]]

# The state of the analysis: the masks of MaskCopies, under "masks", and the
# change masks, under "changes".
State = dict[str, dict]


def _call(op, *args: Expression) -> PointwiseCall:
    return PointwiseCall(Literal(op), args)


def _fold(
    statement: Node, formats: Mapping[Alias, FiberTensorFType]
) -> tuple[Alias, Alias] | None:
    """The (X, T) of statement when it is an in-place fold X[idxs] f= T[idxs]
    with f idempotent and the fill of T the identity of f, else None."""
    match statement:
        case Einsum(op, tns, idxs, Access(source, source_idxs)) if (
            statement.is_inplace
            and not statement.is_store
            and source != tns
            and source_idxs == idxs
            and op.val in IDEMPOTENT_OPS
            and is_identity(op.val.ftype, formats[source].fill_value)
        ):
            return tns, source
    return None


def _equalized(
    statement: Node, masks: Masks, formats: Mapping[Alias, FiberTensorFType]
) -> tuple[Alias, Alias] | None:
    """The (P, X) of statement when it makes P equal X: a copy P = X, or a
    copy P = where(M, X, P) narrowed to an available mask M of P != X."""
    if is_identity_copy(statement, formats):
        return statement.tns, statement.arg.tns
    match statement:
        case Einsum(
            Literal(op),
            tns,
            idxs,
            PointwiseCall(
                Literal(where),
                (
                    Access(mask, mask_idxs),
                    Access(src, src_idxs),
                    Access(kept, kept_idxs),
                ),
            ),
        ) if (
            op is ffuncs.overwrite
            and where is ffuncs.where
            and not statement.is_store
            and kept == tns
            and mask_idxs == src_idxs == kept_idxs == idxs
            and set(masks.get(mask, ())) == {tns, src}
        ):
            return tns, src
    return None


def transfer_changes(
    statement: Node,
    masks: Masks,
    changes: Changes,
    formats: Mapping[Alias, FiberTensorFType],
) -> Changes:
    """The change masks available after statement, given those and the masks
    of MaskCopies available before."""
    defined = get_definitions_in_stmt(statement)
    fold = _fold(statement, formats)
    kept: Changes = {}
    for pair, folded in changes.items():
        if defined & set(folded):
            continue
        if not defined & pair:
            kept[pair] = folded
        elif fold is not None and fold[0] in pair:
            kept[pair] = tuple(dict.fromkeys((*folded, fold[1])))
    equalized = _equalized(statement, masks, formats)
    if equalized is None:
        return kept
    prev, tns = equalized
    equal = [
        other
        for pair, folded in kept.items()
        if not folded and tns in pair
        for other in pair - {tns, prev}
    ]
    kept[frozenset((prev, tns))] = ()
    for other in equal:
        kept[frozenset((prev, other))] = ()
    return kept


def _change_mask(
    lhs: Alias, rhs: Alias, changes: Changes
) -> tuple[Alias, ...]:
    """The Ts marking where lhs and rhs may differ, or none."""
    return changes.get(frozenset((lhs, rhs)), ())


def _narrow(
    expression: Expression,
    changes: Changes,
    formats: Mapping[Alias, FiberTensorFType],
) -> Expression:
    """expression with each P != X narrowed to where its change mask stores
    an entry."""
    match expression:
        case PointwiseCall(Literal(ne), (Access(lhs, lhs_idxs), Access(rhs, rhs_idxs))) if (
            ne is ffuncs.ne and lhs_idxs == rhs_idxs
        ):
            folded = _change_mask(lhs, rhs, changes)
            if not folded:
                return expression
            stored = [
                _call(ffuncs.ne, Access(tns, lhs_idxs), Literal(formats[tns].fill_value.value))
                for tns in folded
            ]
            cond = stored[0]
            for term in stored[1:]:
                cond = _call(ffuncs.logical_or, cond, term)
            return _call(ffuncs.where, cond, expression, Literal(False))
        case PointwiseCall(op, args):
            return PointwiseCall(op, tuple(_narrow(arg, changes, formats) for arg in args))
    return expression


def narrow_statement(
    statement: Node,
    changes: Changes,
    formats: Mapping[Alias, FiberTensorFType],
) -> Node:
    """statement with its comparisons narrowed by the available change masks,
    leaving out those which statement itself writes."""
    if not isinstance(statement, Einsum) or statement.is_store:
        return statement
    changes = {
        pair: folded for pair, folded in changes.items() if statement.tns not in folded
    }
    return replace(statement, arg=_narrow(statement.arg, changes, formats))


def _step(
    statement: Node, state: State, formats: Mapping[Alias, FiberTensorFType]
) -> tuple[Node, State]:
    """statement rewritten, and the state after it. The masks are found on the
    statement before it is rewritten, which compares the same entries."""
    masks = state.get("masks", {})
    changes = state.get("changes", {})
    rewritten = narrow_statement(statement, changes, formats)
    return rewritten, {
        "masks": transfer_masks(statement, masks, formats),
        "changes": transfer_changes(statement, masks, changes, formats),
    }


def _join_changes(changes_1: Changes, changes_2: Changes) -> Changes:
    return {
        pair: tuple(dict.fromkeys((*folded, *changes_2[pair])))
        for pair, folded in changes_1.items()
        if pair in changes_2
    }


class AvailableChangeMasksAnalysis(DataFlowAnalysis):
    """Forward dataflow analysis that computes the change masks available on
    entry to each basic block."""

    def __init__(self, cfg, formats: Mapping[Alias, FiberTensorFType]):
        self.formats = formats
        super().__init__(cfg)

    def stmt_str(self, stmt: Node, state: State) -> str:
        changes = ", ".join(
            f"{' ~ '.join(map(str, pair))} by {', '.join(map(str, folded))}"
            for pair, folded in state.get("changes", {}).items()
        )
        return f"Changes: {{{changes}}} | Stmt: {stmt}"

    def transfer(self, stmts: list[Node], state: State) -> State:
        for statement in stmts:
            _, state = _step(statement, state, self.formats)
        return state

    def join(self, state_1: State, state_2: State) -> State:
        masks_1, masks_2 = state_1.get("masks", {}), state_2.get("masks", {})
        return {
            "masks": {
                mask: compared
                for mask, compared in masks_1.items()
                if masks_2.get(mask) == compared
            },
            "changes": _join_changes(
                state_1.get("changes", {}), state_2.get("changes", {})
            ),
        }

    def direction(self) -> str:
        return "forward"


def _narrow_block(
    statements: list[Node], state: State, formats: Mapping[Alias, FiberTensorFType]
) -> list[Node]:
    rewritten = []
    for statement in statements:
        statement, state = _step(statement, state, formats)
        rewritten.append(statement)
    return rewritten


class OutputActiveSetMaskCopies(Pass[Function]):
    """Pass that narrows comparisons of an output with its previous value to
    the entries of the intermediates folded into it since."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        formats = context.formats
        analysis = AvailableChangeMasksAnalysis(context.cfg, formats)
        analysis.analyze()
        narrowed = context.cfg.map_blocks(
            lambda block: _narrow_block(
                block.statements, analysis.input_states[block.id], formats
            )
        )
        program = Function(program.name, program.args, Body(narrowed.rebuild()))
        context.rebuild_cfg(program)
        return program
