from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from finch.symbolic.dataflow import ControlFlowGraph

from ..analyze import (
    LoopInfo,
    get_lhs_variables,
    get_variables_in_stmt,
    glam_build_cfg,
    glam_desugar,
    number_statements,
)
from ..nodes import (
    Assign,
    Block,
    Call,
    Function,
    GlamNode,
    GlamStatement,
    If,
    Literal,
    NumberedStatement,
    Variable,
    While,
)
from ..runtime.kernel_dispatch import (
    capture_compiled_kernel,
    kernel_site_ready,
    run_compiled_kernel,
)
from .lazy_compute import compute_with_site_id, maybedefer


@dataclass(frozen=True)
class _KernelRegion:
    """A lexical lazy segment selected from one loop CFG block."""

    statement_ids: tuple[int, ...]
    scalar_vars: frozenset[Variable]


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


def _scalar_variables_before_statements(
    block: Block,
    scalar_vars: set[Variable],
    result: dict[int, frozenset[Variable]],
) -> None:
    """Record the conservative scalar state at each numbered statement."""

    current_scalars = set(scalar_vars)
    for stmt in block.body:
        if isinstance(stmt, While):
            _scalar_variables_before_statements(stmt.body, current_scalars, result)
            continue
        if isinstance(stmt, If):
            _scalar_variables_before_statements(
                stmt.then_body, current_scalars, result
            )
            if stmt.else_body is not None:
                _scalar_variables_before_statements(
                    stmt.else_body, current_scalars, result
                )
            continue
        if not isinstance(stmt, NumberedStatement):
            continue
        result[stmt.sid] = frozenset(current_scalars)
        inner = stmt.stmt
        if isinstance(inner, Assign) and isinstance(inner.lhs, Variable):
            if _is_scalar_expr(inner.rhs, current_scalars):
                current_scalars.add(inner.lhs)
            else:
                current_scalars.discard(inner.lhs)


def _region_is_lexically_contiguous(
    block: Block, statement_ids: tuple[int, ...]
) -> bool:
    """Whether IDs occur consecutively in one source-level Glam block."""

    body_ids = tuple(
        stmt.sid for stmt in block.body if isinstance(stmt, NumberedStatement)
    )
    width = len(statement_ids)
    if any(body_ids[i : i + width] == statement_ids for i in range(len(body_ids))):
        return True
    for stmt in block.body:
        if isinstance(stmt, While) and _region_is_lexically_contiguous(
            stmt.body, statement_ids
        ):
            return True
        if isinstance(stmt, If):
            if _region_is_lexically_contiguous(stmt.then_body, statement_ids):
                return True
            if stmt.else_body is not None and _region_is_lexically_contiguous(
                stmt.else_body, statement_ids
            ):
                return True
    return False


def _find_kernel_regions(
    numbered_prgm: Function, cfg: ControlFlowGraph
) -> dict[int, _KernelRegion]:
    """Find unambiguous lazy regions in loop CFG blocks, keyed by first ID."""

    scalar_before: dict[int, frozenset[Variable]] = {}
    _scalar_variables_before_statements(numbered_prgm.body, set(), scalar_before)

    loop_info = LoopInfo(cfg)
    regions: dict[int, _KernelRegion] = {}
    for cfg_block in cfg.blocks.values():
        if not loop_info.is_in_loop(cfg_block):
            continue
        stmts = tuple(
            stmt
            for stmt in cfg_block.statements
            if isinstance(stmt, NumberedStatement)
        )
        lazy_starts = tuple(
            index
            for index, stmt in enumerate(stmts)
            if isinstance(stmt.stmt, Assign)
            and _is_call_to(stmt.stmt.rhs, maybedefer)
        )
        computes = tuple(
            index
            for index, stmt in enumerate(stmts)
            if isinstance(stmt.stmt, Assign)
            and _is_call_to(stmt.stmt.rhs, compute_with_site_id)
        )
        # A block containing more than one marker pair is deliberately left
        # alone.  Keeping one CFG block equal to one outlined segment makes
        # this pass conservative around unusual liveness boundaries.
        if len(lazy_starts) != 1 or len(computes) != 1:
            continue
        start, end = lazy_starts[0], computes[0]
        if start >= end:
            continue
        compute = stmts[end].stmt
        assert isinstance(compute, Assign) and isinstance(compute.rhs, Call)
        if len(compute.rhs.args) != 2 or not isinstance(
            compute.rhs.args[1], Literal
        ):
            continue
        statement_ids = tuple(stmt.sid for stmt in stmts[start : end + 1])
        if not _region_is_lexically_contiguous(numbered_prgm.body, statement_ids):
            continue
        if statement_ids[0] in regions:
            continue
        regions[statement_ids[0]] = _KernelRegion(
            statement_ids, scalar_before[statement_ids[0]]
        )
    return regions


def _outline_region(
    region: tuple[GlamStatement, ...], scalar_vars: frozenset[Variable]
) -> tuple[GlamStatement, ...]:
    """Replace one lazy segment with a warm-up/direct-dispatch branch."""

    compute = region[-1]
    if not (
        isinstance(compute, Assign)
        and isinstance(compute.rhs, Call)
        and len(compute.rhs.args) == 2
        and isinstance(compute.rhs.args[1], Literal)
    ):
        return region
    site_id = compute.rhs.args[1]
    if not isinstance(site_id.val, str):
        return region

    slow_region = region[:-1]
    candidates = _free_variables(slow_region)
    if not candidates:
        return region

    current_scalars = set(scalar_vars)
    deferred_vars: set[Variable] = set()
    shared: list[GlamStatement] = []
    lazy_stmts: list[GlamStatement] = []
    for stmt in slow_region:
        if isinstance(stmt, Assign) and _is_call_to(stmt.rhs, maybedefer):
            # maybedefer is the lazy-region boundary.  Its tuple targets that
            # have not already been proven scalar are the deferred dataflow
            # roots for the rest of this CFG segment.
            deferred_vars.update(get_lhs_variables(stmt) - current_scalars)
            lazy_stmts.append(stmt)
            continue
        is_scalar = (
            isinstance(stmt, Assign)
            and isinstance(stmt.lhs, Variable)
            and _is_scalar_expr(stmt.rhs, current_scalars)
        )
        if is_scalar:
            shared.append(stmt)
            current_scalars.add(stmt.lhs)
            continue

        operands = (
            get_variables_in_stmt(stmt.rhs)
            if isinstance(stmt, Assign)
            else get_variables_in_stmt(stmt)
        )
        if not operands & deferred_vars:
            # This is neither scalar bookkeeping nor dataflow derived from a
            # deferred value.  Keeping it in the warm-up branch would make
            # the direct branch observably skip eager Python work.
            return region
        lazy_stmts.append(stmt)
        if isinstance(stmt, Assign):
            deferred_vars.update(get_lhs_variables(stmt))
            if isinstance(stmt.lhs, Variable):
                current_scalars.discard(stmt.lhs)

    input_var = Variable(f"_glam_kernel_inputs_{uuid4().hex}")
    current_outputs = compute.rhs.args[0]
    if not isinstance(current_outputs, Call):
        return region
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
    return (
        Assign(input_var, Call(Literal(tuple), candidates)),
        *shared,
        If(
            Call(Literal(kernel_site_ready), (site_id,)),
            Block((fast_compute,)),
            Block((*lazy_stmts, slow_compute)),
        ),
    )


def _rewrite_kernel_regions(
    block: Block, regions: dict[int, _KernelRegion]
) -> Block:
    """Apply CFG-selected regions while removing temporary statement numbers."""

    body: list[GlamStatement] = []
    index = 0
    while index < len(block.body):
        stmt = block.body[index]
        if isinstance(stmt, NumberedStatement):
            region = regions.get(stmt.sid)
            if region is not None:
                width = len(region.statement_ids)
                numbered_region = block.body[index : index + width]
                if (
                    len(numbered_region) == width
                    and all(
                        isinstance(item, NumberedStatement)
                        for item in numbered_region
                    )
                    and tuple(item.sid for item in numbered_region) == region.statement_ids
                ):
                    body.extend(
                        _outline_region(
                            tuple(item.stmt for item in numbered_region),
                            region.scalar_vars,
                        )
                    )
                    index += width
                    continue
            body.append(stmt.stmt)
        elif isinstance(stmt, While):
            body.append(While(stmt.cond, _rewrite_kernel_regions(stmt.body, regions)))
        elif isinstance(stmt, If):
            body.append(
                If(
                    stmt.cond,
                    _rewrite_kernel_regions(stmt.then_body, regions),
                    (
                        _rewrite_kernel_regions(stmt.else_body, regions)
                        if stmt.else_body is not None
                        else None
                    ),
                )
            )
        else:
            body.append(stmt)
        index += 1
    return Block(tuple(body))


def insert_kernels(prgm: Function) -> Function:
    """Outline unambiguous lazy loop CFG blocks for direct Julia dispatch."""

    numbered_prgm, _ = number_statements(prgm)
    cfg = glam_build_cfg(glam_desugar(numbered_prgm))
    regions = _find_kernel_regions(numbered_prgm, cfg)
    return Function(
        prgm.name,
        prgm.params,
        _rewrite_kernel_regions(numbered_prgm.body, regions),
        prgm.defaults,
    )
