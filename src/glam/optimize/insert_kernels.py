from __future__ import annotations

from uuid import uuid4

from ..analyze import get_lhs_variables, get_variables_in_stmt
from ..nodes import (
    Assign,
    Block,
    Call,
    Function,
    GlamNode,
    GlamStatement,
    If,
    Literal,
    Variable,
    While,
)
from ..runtime.kernel_dispatch import (
    capture_compiled_kernel,
    kernel_site_ready,
    run_compiled_kernel,
)
from .lazy_compute import compute_with_site_id, maybedefer


def _is_call_to(expr: GlamNode, fn: object) -> bool:
    return isinstance(expr, Call) and isinstance(expr.fn, Literal) and expr.fn.val is fn


def _free_variables(stmts: tuple[GlamStatement, ...]) -> tuple[Variable, ...]:
    """Variables a kernel region needs before its first local definition."""

    defined: set[Variable] = set()
    free: set[Variable] = set()
    for stmt in stmts:
        if isinstance(stmt, Assign):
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
) -> Block:
    """Replace lazy loop regions with direct Julia-kernel dispatch."""

    body: list[GlamStatement] = []
    current_scalars = set(scalar_vars)
    for stmt in block.body:
        if isinstance(stmt, While):
            body.append(
                While(
                    stmt.cond,
                    _outline_kernel_regions(stmt.body, current_scalars, True),
                )
            )
            continue
        if isinstance(stmt, If):
            body.append(
                If(
                    stmt.cond,
                    _outline_kernel_regions(
                        stmt.then_body, current_scalars, in_loop
                    ),
                    (
                        _outline_kernel_regions(
                            stmt.else_body, current_scalars, in_loop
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
                and _is_call_to(body[j].rhs, compute_with_site_id)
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
        region = tuple(body[i:end])
        candidates = _free_variables(region)
        if not candidates:
            outlined.extend(body[i : end + 1])
            i = end + 1
            continue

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
                    Call(Literal(kernel_site_ready), (site_id,)),
                    Block((fast_compute,)),
                    Block((*slow_region, slow_compute)),
                ),
            )
        )
        i = end + 1
    return Block(tuple(outlined))


def kernelize(prgm: GlamNode) -> GlamNode:
    """Outline lazy loop regions for direct Julia-kernel dispatch."""

    if not isinstance(prgm, Function):
        return prgm
    return Function(
        prgm.name,
        prgm.params,
        _outline_kernel_regions(prgm.body, set(), False),
        prgm.defaults,
    )
