from __future__ import annotations

import operator
from typing import Any, cast

from finch.symbolic import Chain, PostWalk, Rewrite
from finch.symbolic.dataflow import ControlFlowGraph

from ..analyze import (
    Definition,
    Loop,
    LoopInfo,
    LoopInvariantAnalysis,
    ReachingDefinitionsAnalysis,
    get_variables_in_stmt,
    glam_build_cfg,
    glam_desugar,
    number_statements,
)
from ..nodes import (
    Assign,
    BinaryOp,
    Block,
    Call,
    Compare,
    GlamNode,
    GlamStatement,
    Keyword,
    Literal,
    NumberedStatement,
    Subscript,
    Variable,
    While,
)

# Supported idempotent operations with their identity elements
IDEMPOTENT_OPS: dict[str, dict[str, Any]] = {
    "min": {"identity": float("inf"), "identity_attr": "inf"},
    "max": {"identity": float("-inf"), "identity_attr": "-inf"},
    "minimum": {"identity": float("inf"), "identity_attr": "inf"},
    "maximum": {"identity": float("-inf"), "identity_attr": "-inf"},
    "or_": {"identity": False, "identity_attr": None},
    "and_": {"identity": True, "identity_attr": None},
}


def get_op_name(node: GlamNode) -> str | None:
    """Extract the string operation name from a function / operator node."""
    match node:
        case Call(Literal(val), (_base, Literal(attr)), _kwargs) if val is getattr:
            return str(attr)
        case Call(Literal(val), _args, _kwargs):
            return getattr(val, "__name__", str(val))
        case Literal(val):
            return getattr(val, "__name__", str(val))
        case Variable(name):
            return name
        case _:
            return None


def get_idempotent_op_info(expr: GlamNode) -> tuple[str, dict[str, Any]] | None:
    """
    Check if an expression or subexpression contains an idempotent operation.
    Returns (op_name, info_dict) if found, else None.
    """
    found: tuple[str, dict[str, Any]] | None = None

    def _check(node: GlamNode) -> GlamNode:
        nonlocal found
        if found is not None:
            return node
        match node:
            case Call(fn, _args, _kwargs):
                name = get_op_name(fn)
                if name in IDEMPOTENT_OPS:
                    found = (name, IDEMPOTENT_OPS[name])
            case BinaryOp(_l, op, _r):
                name = get_op_name(op)
                if name in IDEMPOTENT_OPS:
                    found = (name, IDEMPOTENT_OPS[name])
            case _:
                pass
        return node

    Rewrite(PostWalk(_check))(expr)
    return found


def _get_array_module_var(prgm: GlamNode) -> Variable:
    """Find array library module variable (e.g. xp, np, ft) in the program."""
    for var in get_variables_in_stmt(prgm):
        if var.name in ("xp", "np", "ft"):
            return var
    return Variable("xp")


def _replace_variable_in_expr(
    expr: GlamNode, target: Variable, replacement: Variable
) -> GlamNode:
    """Replace occurrences of target variable with replacement variable in an expression."""

    def _visitor(node: GlamNode) -> GlamNode:
        if isinstance(node, Variable) and node.name == target.name:
            return replacement
        return node

    return Rewrite(PostWalk(_visitor))(expr)


class ActiveSetPass:
    """
    Active Set Optimization pass.

    Loops through basic blocks in the CFG:
    4.1. If the basic block is not within a loop (using LoopInfo API), continues to next basic block.
    4.2. If the basic block is within a loop:
         4.2.1. For each statement with >= 1 non-loop-invariant variable in RHS
                and an idempotent operation:
                - Dict 1 (marked_stmts): keyed by statement id, values = non-loop-invariant variables.
                - Dict 2 (active_vars_needed): marks all these non-loop-invariant variables as True.
         4.2.2. Pre-loop and loop exit active set handling:
                - Inserts pre-loop active set initialization.
                - Updates While loop condition to include active set check.
         4.2.3. Modifies all marked statements from 4.2.1:
                Transforms from A = <idem-op>(B, C) to:
                B_active = B.where(active, B, identity)
                new_dists = <idem-op>(B_active, C)
                new_active = new_dists < B
                A = <idem-op>(A, new_dists)
                active = new_active
    """

    def __init__(
        self,
        cfg: ControlFlowGraph,
        analysis: LoopInvariantAnalysis,
        loop_info: LoopInfo | None = None,
    ) -> None:
        self.cfg = cfg
        self.analysis = analysis
        self.loop_info = loop_info if loop_info is not None else analysis.loop_info

    def run(self, prgm: GlamNode) -> GlamNode:
        xp_var = _get_array_module_var(prgm)

        # 4.2.1: Dicts to record marked statements and active set variables
        marked_stmts: dict[int, list[Variable]] = {}
        active_vars_needed: dict[Variable, bool] = {}

        # 4.1 & 4.2: Loop through basic blocks
        for block in self.cfg.blocks.values():
            # 4.1: If the basic block is not within a loop (using LoopInfo API), continue
            loop = self.loop_info.get_loop_for(block)
            if loop is None:
                continue

            # 4.2: If the basic block is within a loop
            for stmt in block.statements:
                match stmt:
                    case NumberedStatement(Assign(_lhs, rhs), sid):
                        rhs_vars = get_variables_in_stmt(rhs)
                        non_invar_vars = [
                            v
                            for v in rhs_vars
                            if not self.analysis.is_variable_invariant(v, block)
                        ]
                        if (
                            non_invar_vars
                            and get_idempotent_op_info(rhs) is not None
                        ):
                            marked_stmts[sid] = non_invar_vars
                            for v in non_invar_vars:
                                active_vars_needed[v] = True

        if not marked_stmts:
            return prgm

        active_var = Variable("active")
        new_dists_var = Variable("new_dists")
        new_active_var = Variable("new_active")

        # Collect pre-loop initialization statements for active set variables
        pre_loop_inits: dict[int, list[GlamStatement]] = {}
        for target_var in active_vars_needed:
            for block in self.cfg.blocks.values():
                # Only inspect pre-loop blocks (not in loop)
                if self.loop_info.is_in_loop(block):
                    continue
                for stmt in block.statements:
                    match stmt:
                        case NumberedStatement(
                            Assign(Variable(name), rhs), sid
                        ) if name == target_var.name:
                            match rhs:
                                case Call(_fn, args, _kwargs) if len(args) > 0:
                                    shape_arg = args[0]
                                    zeros_fn = Call(
                                        Literal(getattr),
                                        (xp_var, Literal("zeros")),
                                    )
                                    active_init = Assign(
                                        active_var,
                                        Call(
                                            zeros_fn,
                                            (shape_arg,),
                                            (
                                                Keyword(
                                                    "dtype",
                                                    Literal(bool),
                                                ),
                                            ),
                                        ),
                                    )
                                    pre_loop_inits[sid] = [
                                        cast(GlamStatement, stmt),
                                        active_init,
                                    ]
                        case NumberedStatement(
                            Assign(Subscript(Variable(name), slice_expr), _rhs),
                            sid,
                        ) if name == target_var.name:
                            active_set = Assign(
                                Subscript(active_var, slice_expr),
                                Literal(True),
                            )
                            pre_loop_inits[sid] = [
                                cast(GlamStatement, stmt),
                                active_set,
                            ]

        # 4.2.3 & 4.2.2 AST Transformations
        def _visitor(node: GlamNode) -> GlamNode:
            match node:
                # Pre-loop active set initialization
                case NumberedStatement(stmt, sid) if sid in pre_loop_inits:
                    return Block(tuple(pre_loop_inits[sid]))

                # Loop condition: while cond and xp.any(active)
                case While(cond, body):
                    any_fn = Call(
                        Literal(getattr), (xp_var, Literal("any"))
                    )
                    any_active = Call(any_fn, (active_var,))
                    new_cond = BinaryOp(
                        cond, Literal(operator.and_), any_active
                    )
                    return While(new_cond, body)

                # 4.2.3: Modify marked statements from 4.2.1
                case NumberedStatement(Assign(lhs, rhs), sid) if sid in marked_stmts:
                    non_invar_vars = marked_stmts[sid]
                    target_var = non_invar_vars[0]

                    op_info = get_idempotent_op_info(rhs)
                    identity_attr = (
                        op_info[1].get("identity_attr") if op_info else "inf"
                    )

                    b_active_var = Variable(f"{target_var.name}_active")

                    # B_active = xp.where(active, B, identity element)
                    where_fn = Call(
                        Literal(getattr), (xp_var, Literal("where"))
                    )
                    if identity_attr is not None:
                        if identity_attr.startswith("-"):
                            raw_attr = identity_attr[1:]
                            inf_val = Call(
                                Literal(operator.neg),
                                (
                                    Call(
                                        Literal(getattr),
                                        (xp_var, Literal(raw_attr)),
                                    ),
                                ),
                            )
                        else:
                            inf_val = Call(
                                Literal(getattr), (xp_var, Literal(identity_attr))
                            )
                    else:
                        inf_val = (
                            Literal(op_info[1]["identity"])
                            if op_info
                            else Literal(float("inf"))
                        )

                    b_active_stmt = Assign(
                        b_active_var,
                        Call(where_fn, (active_var, target_var, inf_val)),
                    )

                    # Transform rhs by substituting target_var with b_active_var
                    match rhs:
                        case Call(fn, args, kwargs) if (
                            len(args) == 2
                            and isinstance(args[0], Variable)
                            and args[0].name == target_var.name
                        ):
                            # xp.minimum(D, inner)
                            second_arg = args[1]
                            transformed_inner = _replace_variable_in_expr(
                                second_arg, target_var, b_active_var
                            )
                            new_dists_stmt = Assign(
                                new_dists_var, transformed_inner
                            )
                            new_active_stmt = Assign(
                                new_active_var,
                                Compare(
                                    new_dists_var,
                                    Literal(operator.lt),
                                    target_var,
                                ),
                            )
                            update_stmt = Assign(
                                lhs,
                                Call(fn, (target_var, new_dists_var), kwargs),
                            )
                            active_update_stmt = Assign(
                                active_var, new_active_var
                            )
                            return Block(
                                (
                                    b_active_stmt,
                                    new_dists_stmt,
                                    new_active_stmt,
                                    update_stmt,
                                    active_update_stmt,
                                )
                            )
                        case _:
                            # Direct xp.min(D[:, None] + G, axis=0)
                            transformed_rhs = _replace_variable_in_expr(
                                rhs, target_var, b_active_var
                            )
                            new_dists_stmt = Assign(
                                new_dists_var, transformed_rhs
                            )
                            new_active_stmt = Assign(
                                new_active_var,
                                Compare(
                                    new_dists_var,
                                    Literal(operator.lt),
                                    target_var,
                                ),
                            )
                            minimum_fn = Call(
                                Literal(getattr), (xp_var, Literal("minimum"))
                            )
                            update_stmt = Assign(
                                lhs,
                                Call(
                                    minimum_fn,
                                    (target_var, new_dists_var),
                                ),
                            )
                            active_update_stmt = Assign(
                                active_var, new_active_var
                            )
                            return Block(
                                (
                                    b_active_stmt,
                                    new_dists_stmt,
                                    new_active_stmt,
                                    update_stmt,
                                    active_update_stmt,
                                )
                            )

                case _:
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


def active_set_optimization(prgm: GlamNode) -> GlamNode:
    """
    Apply active set optimization to a Glam AST.

    1. Numbers statements and builds CFG.
    2. Runs ReachingDefinitionsAnalysis and LoopInfo.
    3. Runs iterative LoopInvariantAnalysis pass.
    4. Runs ActiveSetPass using LoopInfo to transform idempotent loop statements and active set updates.
    5. Unwraps numbered statements and unnests blocks.
    """
    numbered_prgm, _ = number_statements(prgm)
    desugared_prgm = glam_desugar(numbered_prgm)
    cfg = glam_build_cfg(desugared_prgm)

    loop_info = LoopInfo(cfg)
    analysis = LoopInvariantAnalysis(cfg)
    pass_runner = ActiveSetPass(cfg, analysis, loop_info=loop_info)
    transformed_prgm = pass_runner.run(numbered_prgm)

    return Rewrite(PostWalk(Chain([_unwrap_numbered_stmt, _unnest_block])))(
        transformed_prgm
    )
