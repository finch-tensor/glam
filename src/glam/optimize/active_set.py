from __future__ import annotations

import math
import operator
from typing import Any, cast

from finch.symbolic import Chain, Namespace, PostWalk, Rewrite
from finch.symbolic.dataflow import ControlFlowGraph

from ..analyze import (
    Definition,
    LoopInfo,
    LoopInvariantAnalysis,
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
    Function,
    GlamNode,
    GlamStatement,
    Keyword,
    Literal,
    NumberedStatement,
    Variable,
    While,
)

# Supported idempotent operations with their identity elements
IDEMPOTENT_OPS: dict[str, dict[str, Any]] = {
    "min": {"identity": math.inf, "identity_attr": "inf"},
    "max": {"identity": -math.inf, "identity_attr": "-inf"},
    "minimum": {"identity": math.inf, "identity_attr": "inf"},
    "maximum": {"identity": -math.inf, "identity_attr": "-inf"},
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
    expr: GlamNode, target: Variable, replacement: GlamNode
) -> GlamNode:
    """Replace occurrences of target variable with replacement in an expression."""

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
         4.2.1. For each statement with >= 1 loop-dependent variable (use loop invariant analysis) in RHS and an idempotent operation:
                - Dict 1 (marked_stmts): keyed by statement id, values = loop-dependent variables.
                - Dict 2 (active_vars_needed): use reaching defn analysis result to figure out which defn these variables map to and mark those definitions as needing to produce an active set
                - Dict 3 (loop): append to the loop with the active set name
         4.2.3. Loop through all basic blocks
            - [Active set initialization] When you reach a definition that needs to produce an active set append a statement after the definition which a creates a new variable with the same name as original prefixed with active (look at finch's gensym to get unique name) the tensor shape should be same as that of the definied variable just of a bool type initially set to all true
            - [stopping condition] When the basic block is a loop header append to the loop header with the condition that and atleast one of the active sets in the loop have any true
            - [using active sets] when you reach a marked statement that needs to use an active set fetch the created active set and transform statement A = <idem-op>(B, C) [assuming B needs active set] to A = <idem-op>(A, <idem-op>(B.where(B_active, B, identity of idem-op), C))
            also append gensym(B_old) = B (you will need to keep track of this B_old to use at the end). For other consumers of B using the same definition we dont need to emit a new B_old we can just reuse this one
            - [updating active sets] At the end of the loop ensure you add active = B - B_old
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
        nspc = Namespace(prgm)

        # 4.2.1: Dicts to record marked statements and active set variables
        # Dict 1 (marked_stmts): keyed by statement id, values = loop-dependent variables
        marked_stmts: dict[int, list[Variable]] = {}
        # Dict 2 (active_vars_needed): defn -> active_var
        active_vars_needed: dict[Definition, Variable] = {}
        var_to_active_var: dict[str, Variable] = {}
        # Dict 3 (loop): loop header block id -> list of active set variables
        loop_active_sets: dict[str, list[Variable]] = {}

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
                        loop_dep_vars = [
                            v
                            for v in rhs_vars
                            if not self.analysis.is_variable_invariant(v, block)
                        ]
                        if loop_dep_vars and get_idempotent_op_info(rhs) is not None:
                            marked_stmts[sid] = loop_dep_vars
                            for v in loop_dep_vars:
                                defs = self.analysis.reaching_defs.input_states[
                                    block.id
                                ].get(v, set())
                                for d in defs:
                                    if (
                                        not loop.contains(d.block_id)
                                        and d not in active_vars_needed
                                    ):
                                        act_name = nspc.freshen(f"active_{d.var.name}")
                                        act_var = Variable(act_name)
                                        active_vars_needed[d] = act_var
                                        var_to_active_var[d.var.name] = act_var
                                        loop_list = loop_active_sets.setdefault(
                                            loop.header.id, []
                                        )
                                        if act_var not in loop_list:
                                            loop_list.append(act_var)

        if not marked_stmts:
            return prgm

        # Store the active-set stopping condition in a variable rather than
        # evaluating ``xp.any`` in the loop header.  It starts true so the
        # first iteration is always considered, then is refreshed after the
        # active sets have been updated at the end of each iteration.
        active_sets_have_values = Variable(
            nspc.freshen("active_sets_have_values")
        )

        # Collect pre-loop initialization statements for active set variables
        pre_loop_inits: dict[int, list[GlamStatement]] = {}
        for d, act_var in active_vars_needed.items():
            if d.sid != -1:
                shape_arg = None
                target_sid = d.sid
                match d.stmt:
                    case Assign(_lhs, rhs):
                        match rhs:
                            case Call(
                                Call(
                                    Literal(getattr),
                                    (Variable(name), Literal("full")),
                                ),
                                args,
                                _kwargs,
                            ) if name == xp_var.name and len(args) > 0:
                                shape_arg = args[0]
                            case _:
                                pass
                if shape_arg is None:
                    for block in self.cfg.blocks.values():
                        if self.loop_info.is_in_loop(block):
                            continue
                        for stmt in block.statements:
                            match stmt:
                                case NumberedStatement(
                                    Assign(Variable(name), rhs), sid
                                ) if name == d.var.name:
                                    target_sid = sid
                                    match rhs:
                                        case Call(
                                            Call(
                                                Literal(getattr),
                                                (Variable(xp_name), Literal("full")),
                                            ),
                                            args,
                                            _kwargs,
                                        ) if xp_name == xp_var.name and len(args) > 0:
                                            shape_arg = args[0]
                                        case _:
                                            shape_arg = Call(
                                                Literal(getattr),
                                                (d.var, Literal("shape")),
                                            )
                if shape_arg is None:
                    shape_arg = Call(Literal(getattr), (d.var, Literal("shape")))

                full_fn = Call(Literal(getattr), (xp_var, Literal("full")))
                active_init = Assign(
                    act_var,
                    Call(
                        full_fn,
                        (shape_arg, Literal(True)),
                        (Keyword("dtype", Literal(bool)),),
                    ),
                )
                pre_loop_inits[target_sid] = active_init

        old_vars: dict[str, Variable] = {}
        emitted_old: set[str] = set()

        # 4.2.3: AST Transformations
        def _visitor(node: GlamNode) -> GlamNode:
            match node:
                # [Active set initialization]
                case NumberedStatement(stmt, sid) if sid in pre_loop_inits:
                    return Block(
                        (
                            NumberedStatement(stmt, sid),
                            pre_loop_inits[sid],
                        )
                    )

                # [stopping condition] & [updating active sets]
                case While(cond, body):
                    loop_acts = list(var_to_active_var.values())
                    if loop_acts:
                        any_fn = Call(Literal(getattr), (xp_var, Literal("any")))
                        act_conds = [Call(any_fn, (av,)) for av in loop_acts]
                        combined_act_cond = act_conds[0]
                        for c in act_conds[1:]:
                            combined_act_cond = BinaryOp(
                                combined_act_cond, Literal(operator.or_), c
                            )
                        new_cond = BinaryOp(
                            cond,
                            Literal(operator.and_),
                            active_sets_have_values,
                        )
                    else:
                        new_cond = cond

                    # Append active set update at end of loop body
                    updated_body_stmts = list(body.body)
                    for target_name, b_old_var in old_vars.items():
                        b_var = Variable(target_name)
                        act_var = var_to_active_var.get(
                            target_name, Variable(f"active_{target_name}")
                        )
                        active_update = Assign(
                            act_var,
                            Compare(b_var, Literal(operator.ne), b_old_var),
                        )
                        updated_body_stmts.append(active_update)

                    if loop_acts:
                        updated_body_stmts.append(
                            Assign(active_sets_have_values, combined_act_cond)
                        )

                    return While(new_cond, Block(tuple(updated_body_stmts)))

                # [using active sets]
                case NumberedStatement(Assign(lhs, rhs), sid) if sid in marked_stmts:
                    loop_dep_vars = marked_stmts[sid]
                    target_var = loop_dep_vars[0]
                    act_var = var_to_active_var.get(
                        target_var.name, Variable(f"active_{target_var.name}")
                    )

                    if target_var.name not in old_vars:
                        old_vars[target_var.name] = Variable(
                            nspc.freshen(f"{target_var.name}_old")
                        )

                    b_old_var = old_vars[target_var.name]
                    stmts_to_emit: list[GlamStatement] = []
                    if target_var.name not in emitted_old:
                        stmts_to_emit.append(Assign(b_old_var, target_var))
                        emitted_old.add(target_var.name)

                    op_info = get_idempotent_op_info(rhs)
                    identity_attr = (
                        op_info[1].get("identity_attr") if op_info else "inf"
                    )
                    if identity_attr is not None:
                        math_module = Literal(math)
                        if identity_attr.startswith("-"):
                            raw_attr = identity_attr[1:]
                            inf_val = Call(
                                Literal(operator.neg),
                                (
                                    Call(
                                        Literal(getattr),
                                        (math_module, Literal(raw_attr)),
                                    ),
                                ),
                            )
                        else:
                            inf_val = Call(
                                Literal(getattr),
                                (math_module, Literal(identity_attr)),
                            )
                    else:
                        inf_val = (
                            Literal(op_info[1]["identity"])
                            if op_info
                            else Literal(math.inf)
                        )

                    where_fn = Call(Literal(getattr), (xp_var, Literal("where")))
                    where_call = Call(where_fn, (act_var, target_var, inf_val))

                    match rhs:
                        case Call(fn, args, kwargs) if (
                            len(args) == 2
                            and isinstance(args[0], Variable)
                            and args[0].name == target_var.name
                        ):
                            second_arg = args[1]
                            transformed_inner = _replace_variable_in_expr(
                                second_arg, target_var, where_call
                            )
                            update_stmt = Assign(
                                lhs,
                                Call(fn, (target_var, transformed_inner), kwargs),
                            )
                        case _:
                            transformed_rhs = _replace_variable_in_expr(
                                rhs, target_var, where_call
                            )
                            minimum_fn = Call(
                                Literal(getattr), (xp_var, Literal("minimum"))
                            )
                            update_stmt = Assign(
                                lhs,
                                Call(minimum_fn, (target_var, transformed_rhs)),
                            )

                    stmts_to_emit.append(update_stmt)
                    return Block(tuple(stmts_to_emit))

                case _:
                    return node

        transformed_prgm = Rewrite(PostWalk(_visitor))(prgm)
        if isinstance(transformed_prgm, Function):
            return Function(
                transformed_prgm.name,
                transformed_prgm.params,
                Block(
                    (
                        Assign(active_sets_have_values, Literal(True)),
                        *transformed_prgm.body.body,
                    )
                ),
                transformed_prgm.defaults,
            )
        return transformed_prgm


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
