from __future__ import annotations

from typing import cast
from uuid import uuid4

from finch.interface import defer
from finch.symbolic import Chain, Namespace, PostWalk, Rewrite

from ..runtime.kernel_dispatch import (
    begin_kernel_invocation,
    capture_compiled_kernel,
    direct_array_namespace,
    kernel_site_ready,
    materialize,
    run_compiled_kernel,
)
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
    ExprStmt,
    Function,
    GlamNode,
    GlamStatement,
    If,
    Literal,
    NumberedStatement,
    Return,
    Variable,
    While,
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


def _direct_eager_array_calls(prgm: GlamNode) -> GlamNode:
    """Route eager Array-API calls through direct Julia dispatch sites."""

    if not isinstance(prgm, Function):
        return prgm
    array_var = next(
        (param for param in prgm.params if param.name in {"xp", "np", "ft"}),
        None,
    )
    if array_var is None:
        return prgm
    return Function(
        prgm.name,
        prgm.params,
        Block(
            (
                Assign(
                    array_var,
                    Call(
                        Literal(direct_array_namespace),
                        (array_var, Literal(uuid4().hex)),
                    ),
                ),
                *prgm.body.body,
            )
        ),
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
                            Literal(materialize),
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
                            Literal(materialize),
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


def _is_call_to(expr: GlamNode, fn: object) -> bool:
    return isinstance(expr, Call) and isinstance(expr.fn, Literal) and expr.fn.val is fn


def _free_variables(stmts: tuple[GlamStatement, ...]) -> tuple[Variable, ...]:
    """Variables a kernel region needs before its first local definition."""

    defined: set[Variable] = set()
    free: set[Variable] = set()
    for stmt in stmts:
        if isinstance(stmt, Assign):
            # Assignment targets are not uses.  This matters for ``D = f(D)``:
            # D is a kernel input only because it occurs on the RHS.
            free.update(get_variables_in_stmt(stmt.rhs) - defined)
            defined.update(get_lhs_variables(stmt))
        else:
            free.update(get_variables_in_stmt(stmt) - defined)
    return tuple(sorted(free, key=lambda var: var.name))


def _is_scalar_expr(expr: GlamNode, scalar_vars: set[Variable]) -> bool:
    """Conservatively recognize Python loop counters and similar scalars."""

    match expr:
        case Literal():
            return True
        case Variable() as var:
            return var in scalar_vars
        case _:
            # Calls, subscripts, and Array-API expressions may produce a Finch
            # lazy tensor.  The remaining expression forms are operator trees.
            if isinstance(expr, Call):
                return False
            children = getattr(expr, "children", ())
            return bool(children) and all(
                _is_scalar_expr(child, scalar_vars) for child in children
            )


def _outline_kernel_regions(
    block: Block,
    scalar_vars: set[Variable],
    in_loop: bool,
    kernel_site_ids: set[str],
) -> Block:
    """Replace a lazy loop region with a direct-Julia fast branch.

    The slow branch is exactly the old lazy graph construction and establishes
    the Julia binding map once.  The fast branch receives the values live at
    the start of the region and calls the compiled Finch kernel directly.
    """

    body: list[GlamStatement] = []
    current_scalars = set(scalar_vars)
    for stmt in block.body:
        if isinstance(stmt, While):
            body.append(
                While(
                    stmt.cond,
                    _outline_kernel_regions(
                        stmt.body, current_scalars, True, kernel_site_ids
                    ),
                )
            )
            continue
        if isinstance(stmt, If):
            body.append(
                If(
                    stmt.cond,
                    _outline_kernel_regions(
                        stmt.then_body, current_scalars, in_loop, kernel_site_ids
                    ),
                    (
                        _outline_kernel_regions(
                            stmt.else_body,
                            current_scalars,
                            in_loop,
                            kernel_site_ids,
                        )
                        if stmt.else_body is not None
                        else None
                    ),
                )
            )
            continue
        body.append(stmt)
        if isinstance(stmt, Assign) and isinstance(stmt.lhs, Variable):
            if _is_scalar_expr(stmt.rhs, current_scalars):
                current_scalars.add(stmt.lhs)
            else:
                current_scalars.discard(stmt.lhs)

    if not in_loop:
        return Block(tuple(body))

    outlined: list[GlamStatement] = []
    i = 0
    while i < len(body):
        # Lazy regions start at the defer inserted at a basic-block boundary.
        if not (
            isinstance(body[i], Assign)
            and _is_call_to(body[i].rhs, maybedefer)
        ):
            outlined.append(body[i])
            i += 1
            continue

        end = next(
            (
                j
                for j in range(i + 1, len(body))
                if isinstance(body[j], Assign)
                and _is_call_to(body[j].rhs, materialize)
            ),
            None,
        )
        if end is None:
            outlined.append(body[i])
            i += 1
            continue

        compute = body[end]
        assert isinstance(compute, Assign) and isinstance(compute.rhs, Call)
        if len(compute.rhs.args) != 2 or not isinstance(compute.rhs.args[1], Literal):
            outlined.extend(body[i : end + 1])
            i = end + 1
            continue
        site_id = compute.rhs.args[1]
        assert isinstance(site_id.val, str)
        kernel_site_ids.add(site_id.val)
        region = tuple(body[i:end])
        candidates = _free_variables(region)
        if not candidates:
            outlined.extend(body[i : end + 1])
            i = end + 1
            continue

        # Counters are cheap Python work.  Hoist only assignments which are
        # provably scalar, so the fast branch preserves the source loop's
        # Python control-flow state (e.g. ``t = t + 1``).
        shared = tuple(
            stmt
            for stmt in region
            if isinstance(stmt, Assign)
            and isinstance(stmt.lhs, Variable)
            and _is_scalar_expr(stmt.rhs, current_scalars)
        )
        slow_region = tuple(stmt for stmt in region if stmt not in shared)
        input_var = Variable(f"_glam_kernel_inputs_{uuid4().hex}")
        inputs = Call(Literal(tuple), candidates)
        current_outputs = compute.rhs.args[0]
        assert isinstance(current_outputs, Call)
        slow_compute = Assign(
            compute.lhs,
            Call(
                Literal(capture_compiled_kernel),
                (current_outputs, input_var, site_id),
            ),
        )
        fast_compute = Assign(
            compute.lhs,
            Call(
                Literal(run_compiled_kernel),
                (input_var, current_outputs, site_id),
            ),
        )
        outlined.extend(
            (
                Assign(input_var, inputs),
                *shared,
                If(
                    Call(Literal(kernel_site_ready), (site_id, input_var)),
                    Block((fast_compute,)),
                    Block((*slow_region, slow_compute)),
                ),
            )
        )
        i = end + 1
    return Block(tuple(outlined))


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
    if isinstance(result, Function):
        kernel_site_ids: set[str] = set()
        outlined_body = _outline_kernel_regions(
            result.body, set(), False, kernel_site_ids
        )
        invocation_start: tuple[GlamStatement, ...] = ()
        if kernel_site_ids:
            invocation_start = (
                ExprStmt(
                    Call(
                        Literal(begin_kernel_invocation),
                        (
                            Call(
                                Literal(tuple),
                                tuple(
                                    Literal(site_id)
                                    for site_id in sorted(kernel_site_ids)
                                ),
                            ),
                        ),
                    )
                ),
            )
        result = Function(
            result.name,
            result.params,
            Block((*invocation_start, *outlined_body.body)),
            result.defaults,
        )
    return _direct_eager_array_calls(result)
    direct_array_namespace,
