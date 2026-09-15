"""Finch Tensor's lazy/compute insertion pass with kernel-site markers.

This module is vendored from Finch Tensor. Its only behavioral addition is
``compute_with_site_id``, a shallow wrapper over Finch ``compute``. The marker
carries a unique site ID so the downstream kernel-insertion pass can identify
and rewrite lazy compute regions for direct kernel dispatch.
"""

from __future__ import annotations

from typing import cast
from uuid import uuid4

from finch.interface import defer
from finch.interface.fuse import compute as finch_compute
from finch.symbolic import Chain, Namespace, PostWalk, Rewrite

from ..analyze import (
    LivenessAnalysis,
    get_variables_in_stmt,
    glam_build_cfg,
    glam_desugar,
    number_statements,
)
from ..nodes import (
    Assign,
    Block,
    Break,
    Call,
    GlamNode,
    GlamStatement,
    Literal,
    NumberedStatement,
    Return,
    Variable,
)


def maybedefer(arrs):
    """
    Wrap tensors in defer if they are multi-dimensional array-like objects.
    """
    return tuple(
        defer(arr) if isinstance(getattr(arr, "ndim", None), int) else arr
        for arr in arrs
    )


def compute_with_site_id(arg, site_id: str):
    """Materialize through Finch; ``site_id`` identifies this site to outlining."""

    return finch_compute(arg)


def _get_stmt_bounds(stmts: list[GlamNode]) -> tuple[int, int]:
    """Find the first and last numbered statement IDs in a block."""
    if not stmts:
        return -1, -1

    top_id = -1
    bot_id = -1
    for stmt in stmts:
        if isinstance(stmt, NumberedStatement):
            if top_id == -1:
                top_id = stmt.sid
            bot_id = stmt.sid
    return top_id, bot_id


def _insert_lazy(
    prgm: GlamNode, lazy_sid: int, vars: set[Variable]
) -> GlamNode:
    """Insert maybedefer call before the statement at lazy_sid."""

    def _visitor(node: GlamNode) -> GlamNode:
        match node:
            case NumberedStatement(stmt, sid) if sid == lazy_sid and not isinstance(
                stmt, (Return, Break)
            ):
                lazy_vars = tuple(sorted(vars, key=lambda var: var.name))
                lazy_vars_tuple = Call(Literal(tuple), lazy_vars)
                lazies = (
                    Assign(
                        lazy_vars_tuple,
                        Call(Literal(maybedefer), (lazy_vars_tuple,)),
                    ),
                )
                return Block(lazies + (node,))
            case node:
                return node

    return Rewrite(PostWalk(_visitor))(prgm)


def _insert_compute(
    prgm: GlamNode, compute_sid: int, vars: set[Variable], nspc: Namespace
) -> GlamNode:
    """Insert compute call after the statement at compute_sid."""

    # ``Namespace`` names are unique only within one transformed Glam
    # function.  The execution-template cache is process-wide (per thread),
    # so qualify them with a compilation-unique prefix as well.
    site_namespace = uuid4().hex

    def _visitor(node: GlamNode) -> GlamNode:
        match node:
            # In the case of returns, assign expressions, compute, and return
            case NumberedStatement(Return(ret_expr), sid) if sid == compute_sid:
                return_vars_to_defer = set()
                for expr in ret_expr:
                    for var in get_variables_in_stmt(expr):
                        return_vars_to_defer.add(var)
                lazy_vars = tuple(sorted(return_vars_to_defer, key=lambda var: var.name))
                lazy_vars_tuple = Call(Literal(tuple), lazy_vars)
                lazies = (
                    Assign(
                        lazy_vars_tuple,
                        Call(Literal(defer), (lazy_vars_tuple,)),
                    ),
                )
                exprs_to_compute = ()
                return_vars = ()
                for i, expr in enumerate(ret_expr):
                    if isinstance(expr, Variable) and expr in return_vars_to_defer:
                        return_vars += (expr,)
                    else:
                        new_var = Variable(nspc.freshen("ret_" + str(i)))
                        exprs_to_compute += (Assign(new_var, expr),)
                        return_vars += (new_var,)
                return_vars_tuple = Call(Literal(tuple), return_vars)
                site_id = Literal(
                    f"{site_namespace}:{nspc.freshen('compute_site')}"
                )
                exprs_to_compute += (
                    Assign(
                        return_vars_tuple,
                        Call(
                            Literal(compute_with_site_id),
                            (return_vars_tuple, site_id),
                        ),
                    ),
                )
                return Block(lazies + exprs_to_compute + (Return(return_vars),))
            case NumberedStatement(stmt, sid) if sid == compute_sid:
                if not vars:
                    return node
                compute_vars = tuple(sorted(vars, key=lambda var: var.name))
                compute_vars_tuple = Call(Literal(tuple), compute_vars)
                # The ID is embedded in the generated function, so a loop
                # revisits the same execution-template cache on every trip.
                site_id = Literal(
                    f"{site_namespace}:{nspc.freshen('compute_site')}"
                )
                computes = (
                    Assign(
                        compute_vars_tuple,
                        Call(
                            Literal(compute_with_site_id),
                            (compute_vars_tuple, site_id),
                        ),
                    ),
                )
                match stmt:
                    case Return():
                        return Block(computes + (node,))
                    case Break():
                        return Block(computes + (node,))
                    case stmt:
                        return Block((node,) + computes)
            case node:
                return node

    return Rewrite(PostWalk(_visitor))(prgm)


def _unwrap_numbered_stmt(node: GlamNode) -> GlamNode:
    match node:
        case NumberedStatement(stmt, _):
            return stmt
        case node:
            return node


def _unnest_block(node: GlamNode) -> GlamNode:
    match node:
        case Block(bodies):
            new_bodies: list[GlamStatement] = []
            for b in bodies:
                b2 = _unnest_block(b)
                if isinstance(b2, Block):
                    new_bodies.extend(b2.body)
                else:
                    new_bodies.append(cast(GlamStatement, b2))
            return Block(tuple(new_bodies))
        case node:
            return node

def insert_lazy_and_compute(prgm: GlamNode) -> GlamNode:
    """
    Insert defer/maybedefer and compute calls around basic blocks based on liveness analysis.
    """
    nspc = Namespace(prgm)
    numbered_prgm, _ = number_statements(prgm)
    desugared_prgm = glam_desugar(numbered_prgm)
    cfg = glam_build_cfg(desugared_prgm)
    liveness = LivenessAnalysis(cfg)
    liveness.analyze()
    for block in cfg.blocks.values():
        live_outputs = set(
            liveness.input_states[block.id].keys()
        )  # Backwards analysis: live outputs are block input state
        live_inputs = set(
            liveness.output_states[block.id].keys()
        )  # Backwards analysis: live inputs are block output state

        # If the BB has a control statement, the uses within that
        # statement need to be computed since python can't handle lazy
        control_uses: set[Variable] = set()
        for stmt in block.statements:
            if not isinstance(stmt, NumberedStatement):
                control_uses.update(get_variables_in_stmt(stmt))

        min_id, max_id = _get_stmt_bounds(block.statements)
        numbered_prgm = _insert_lazy(numbered_prgm, min_id, live_inputs)
        numbered_prgm = _insert_compute(
            numbered_prgm, max_id, live_outputs | control_uses, nspc
        )
    result = Rewrite(PostWalk(Chain([_unwrap_numbered_stmt, _unnest_block])))(
        numbered_prgm
    )
    return result
