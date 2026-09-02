from __future__ import annotations

import operator
from typing import Any, cast

from finch.symbolic import Chain, PostWalk, Rewrite
from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph, DataFlowAnalysis

from ..nodes import (
    Assign,
    BinaryOp,
    Block,
    Break,
    Call,
    Compare,
    GlamNode,
    GlamStatement,
    If,
    Keyword,
    Literal,
    Subscript,
    Variable,
    While,
)
from .cfg_builder import (
    NumberedStatement,
    glam_build_cfg,
    glam_desugar,
    number_statements,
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


def get_variables_in_stmt(stmt: GlamNode) -> set[Variable]:
    """Gather all Variable nodes within an AST node."""
    var_set: set[Variable] = set()

    def _gatherer(node: GlamNode) -> GlamNode:
        if isinstance(node, Variable):
            var_set.add(node)
        return node

    Rewrite(PostWalk(_gatherer))(stmt)
    return var_set


def get_lhs_variables(stmt: GlamNode) -> set[Variable]:
    """Extract LHS target variable(s) from an assignment statement."""
    match stmt:
        case NumberedStatement(Assign(lhs, _), _) | Assign(lhs, _):
            match lhs:
                case Variable():
                    return {lhs}
                case Subscript(val, _):
                    if isinstance(val, Variable):
                        return {val}
                    return get_variables_in_stmt(val)
                case Call(Literal(val), args) if val is tuple:
                    res: set[Variable] = set()
                    for arg in args:
                        res |= get_variables_in_stmt(arg)
                    return res
                case _:
                    return get_variables_in_stmt(lhs)
        case _:
            return set()


def is_block_in_loop(block: BasicBlock) -> bool:
    """
    Check if a basic block is within a loop in the CFG.
    Returns True if the block can reach itself via a non-empty path.
    """
    visited: set[BasicBlock] = set()
    queue: list[BasicBlock] = list(block.successors)
    while queue:
        curr = queue.pop(0)
        if curr == block:
            return True
        if curr not in visited:
            visited.add(curr)
            queue.extend(curr.successors)
    return False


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


class LoopInvariantAnalysis(DataFlowAnalysis):
    """
    Forward dataflow analysis to compute loop invariant and non-loop-invariant variables.

    - Transfer function: walks statements in a basic block. If a statement's RHS
      consists entirely of loop-invariant variables (or literals), marks LHS as invariant.
      Otherwise, marks LHS as loop variant (non-invariant).
    - Join: performs intersection across predecessor states.
    - Direction: forward.
    """

    def __init__(self, cfg: ControlFlowGraph) -> None:
        super().__init__(cfg)
        self.loop_assigned_vars: set[Variable] = set()
        for block in cfg.blocks.values():
            if is_block_in_loop(block):
                for stmt in block.statements:
                    self.loop_assigned_vars |= get_lhs_variables(stmt)

    def stmt_str(self, stmt: GlamNode, state: dict) -> str:
        invar_vars = ", ".join(f"{var}" for var, is_inv in state.items() if is_inv)
        return f"Invariant vars: {{{invar_vars}}} | Stmt: {stmt}"

    def transfer(self, stmts: list[GlamNode], state: dict) -> dict:
        """
        Walk through statements in a basic block. If for a statement its RHS is
        all loop invariant (based on the existing state) or is a literal, mark LHS
        as invariant. If not all invariant/literal, mark LHS as variant (False).
        """
        new_state = state.copy()
        for stmt in stmts:
            match stmt:
                case NumberedStatement(Assign(lhs, rhs), _) | Assign(lhs, rhs):
                    # Parameter initialization in function prologue
                    if (
                        isinstance(lhs, Variable)
                        and isinstance(rhs, Variable)
                        and lhs.name == rhs.name
                    ):
                        new_state[lhs] = True
                        continue

                    lhs_vars = get_lhs_variables(stmt)
                    rhs_vars = get_variables_in_stmt(rhs)
                    if isinstance(lhs, Subscript):
                        rhs_vars = rhs_vars | get_variables_in_stmt(lhs.slice)

                    all_invar = all(new_state.get(v) is True for v in rhs_vars)
                    for v in lhs_vars:
                        new_state[v] = all_invar
                case _:
                    pass
        return new_state

    def join(self, state_1: dict, state_2: dict) -> dict:
        """Perform intersection: a variable is invariant only if it is True in both states."""
        if not state_1:
            return state_2.copy()
        if not state_2:
            return state_1.copy()
        res: dict[Variable, bool] = {}
        all_keys = set(state_1.keys()) | set(state_2.keys())
        for k in all_keys:
            if state_1.get(k) is True and state_2.get(k) is True:
                res[k] = True
            else:
                res[k] = False
        return res

    def direction(self) -> str:
        return "forward"

    def analyze(self) -> None:
        """
        Perform forward dataflow analysis on the CFG worklist.
        Initializes loop-assigned variables on entering loops to ensure
        correct fixed-point convergence.
        """
        work_list: list[BasicBlock] = list(self.cfg.blocks.values())
        visited_blocks: set[str] = set()

        while work_list:
            block = work_list.pop(0)
            visited_preds = [
                pred for pred in block.predecessors if pred.id in visited_blocks
            ]

            if not visited_preds:
                input_state: dict[Variable, bool] = {}
            else:
                pred_outputs = [
                    self.output_states.get(pred.id, {}) for pred in visited_preds
                ]
                input_state = pred_outputs[0].copy()
                for pred_output in pred_outputs[1:]:
                    input_state = self.join(input_state, pred_output)

            # When entering a loop block, variables modified in the loop start as variant
            if is_block_in_loop(block) and block.id not in visited_blocks:
                for v in self.loop_assigned_vars:
                    input_state[v] = False

            self.input_states[block.id] = input_state
            output_state = self.transfer(block.statements, input_state)
            visited_blocks.add(block.id)

            if output_state != self.output_states.get(block.id, {}):
                self.output_states[block.id] = output_state
                for succ in block.successors:
                    if succ not in work_list:
                        work_list.append(succ)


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


def _get_stmt_sid(stmt: GlamNode) -> int | None:
    match stmt:
        case NumberedStatement(_, sid):
            return sid
        case _:
            return None


class ActiveSetPass:
    """
    Active Set Optimization pass.

    Loops through basic blocks in the CFG:
    4.1. If the basic block is not within a loop, continues to next basic block.
    4.2. If the basic block is within a loop:
         4.2.1. For each statement with >= 1 non-loop-invariant variable in RHS
                and an idempotent operation:
                - Dict 1 (marked_stmts): keyed by statement id, values = non-loop-invariant variables.
                - Dict 2 (active_vars_needed): marks all these non-loop-invariant variables as True.
         4.2.2. When reaching a basic block where a variable is in the active set list,
                inserts at the end of the basic block:
                non_loop_invar_var_active = new_non_loop_invar_var_name - non_loop_invar_var_name;
                non_loop_invar_var_name = new_non_loop_invar_var_name;
                if all the active sets are empty then break;
         4.2.3. Modifies all marked statements from 4.2.1:
                Transforms from A = <idem-op>(B, C) to:
                B_active = B.where(active, B, identity)
                new_dists = <idem-op>(B_active, C)
                new_active = new_dists < B
                A = <idem-op>(A, new_dists)
                active = new_active
    """

    def __init__(self, cfg: ControlFlowGraph, analysis: LoopInvariantAnalysis) -> None:
        self.cfg = cfg
        self.analysis = analysis

    def run(self, prgm: GlamNode) -> GlamNode:
        xp_var = _get_array_module_var(prgm)

        # 4.2.1: Dicts to record marked statements and active set variables
        marked_stmts: dict[int, list[Variable]] = {}
        active_vars_needed: dict[Variable, bool] = {}

        # 4.1 & 4.2: Loop through basic blocks
        for block in self.cfg.blocks.values():
            if not is_block_in_loop(block):
                continue

            state = self.analysis.input_states.get(block.id, {})
            for stmt in block.statements:
                match stmt:
                    case NumberedStatement(Assign(_lhs, rhs), sid):
                        rhs_vars = get_variables_in_stmt(rhs)
                        non_invar_vars = [
                            v for v in rhs_vars if state.get(v) is not True
                        ]
                        if non_invar_vars and get_idempotent_op_info(rhs) is not None:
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
                if is_block_in_loop(block):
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
                    # Match pattern: A = <idem-op>(A, inner) or direct A = <idem-op>(B_active, C)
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
    2. Runs LoopInvariantAnalysis dataflow pass.
    3. Runs ActiveSetPass to transform idempotent loop statements and active set updates.
    4. Unwraps numbered statements and unnests blocks.
    """
    numbered_prgm, _ = number_statements(prgm)
    desugared_prgm = glam_desugar(numbered_prgm)
    cfg = glam_build_cfg(desugared_prgm)

    analysis = LoopInvariantAnalysis(cfg)
    analysis.analyze()

    pass_runner = ActiveSetPass(cfg, analysis)
    transformed_prgm = pass_runner.run(numbered_prgm)

    return Rewrite(PostWalk(Chain([_unwrap_numbered_stmt, _unnest_block])))(
        transformed_prgm
    )
