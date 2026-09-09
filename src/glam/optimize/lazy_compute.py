from __future__ import annotations

from typing import cast
from uuid import uuid4

from finch.interface import defer
from finch.symbolic import Chain, Namespace, PostWalk, Rewrite

from ..compute_cache import cached_array_namespace, cached_compute
from ..analyze import (
    LivenessAnalysis,
    get_lhs_variables,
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
    Function,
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


def _cache_eager_array_calls(prgm: GlamNode) -> GlamNode:
    """Route direct Finch Array-API calls through the prepared-plan cache."""

    if not isinstance(prgm, Function):
        return prgm
    array_var = next(
        (param for param in prgm.params if param.name in {"xp", "np", "ft"}),
        None,
    )
    if array_var is None:
        return prgm
    wrap_namespace = Assign(
        array_var,
        Call(
            Literal(cached_array_namespace),
            (array_var, Literal(uuid4().hex)),
        ),
    )
    return Function(
        prgm.name,
        prgm.params,
        Block((wrap_namespace, *prgm.body.body)),
        prgm.defaults,
    )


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
                            Literal(cached_compute),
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
                            Literal(cached_compute),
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


def _get_lhs_non_identity(stmt: GlamNode) -> set[Variable]:
    match stmt:
        case NumberedStatement(Assign(Variable(n1), Variable(n2)), _) if n1 == n2:
            return set()
        case Assign(Variable(n1), Variable(n2)) if n1 == n2:
            return set()
        case _:
            return get_lhs_variables(stmt)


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

        block_defs: set[Variable] = set()
        control_uses: set[Variable] = set()
        for s in block.statements:
            block_defs.update(_get_lhs_non_identity(s))
            # CFG loop and branch conditions are emitted as unnumbered
            # expressions.  Values they consume must be materialized before
            # control returns to the Python interpreter.
            if not isinstance(s, NumberedStatement):
                control_uses.update(get_variables_in_stmt(s))

        lazy_vars = live_inputs.intersection(block_defs)
        compute_vars = (live_outputs | control_uses).intersection(block_defs)

        min_id, max_id = _get_stmt_bounds(block.statements)
        if lazy_vars and min_id != -1:
            numbered_prgm = _insert_lazy(numbered_prgm, min_id, lazy_vars)
        if compute_vars and max_id != -1:
            numbered_prgm = _insert_compute(
                numbered_prgm, max_id, compute_vars, nspc
            )
    result = Rewrite(PostWalk(Chain([_unwrap_numbered_stmt, _unnest_block])))(
        numbered_prgm
    )
    return _cache_eager_array_calls(result)
