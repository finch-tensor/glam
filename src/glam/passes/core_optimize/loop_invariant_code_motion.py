"""Move tensor creations, elementwise maps and custom constructors out of the loops
they do not depend on, e.g. the allocation of the fresh alias of RemoveReadWriteOverlapPass in

    while cond
        D' = Tensor(size(D, 0))
        D'[j] min= D[i] + G[i, j]
        D[j] = D'[j]
    end

becomes

    D' = Tensor(size(D, 0))
    while cond
        D'[j] min= D[i] + G[i, j]
        D[j] = D'[j]
    end

and the transpose InsertPushPullTraversal adds to a branch of a loop in

    while cond
        if c[]
            G_T = transpose(G)
            F'[j] or= F[i] and G_T[j, i]
        ...

moves before the loop too. Passes create the aliases they introduce right
above the statements which write them, and leave moving them out of loops to
this pass.

An allocation of T in a loop is moved right before the loop when

    1. its shape is the same in every iteration. An extent read from a scalar
       which the loop defines only as the size of a tensor it does not create
       is, and its definition moves with the allocation,
    2. T is not live on entry to the loop, so neither the code after the
       loop nor a later iteration reads a T from before the allocation, and
    3. no later iteration reads the created value: either nothing reads it,
       or the allocation is the only statement of the loop which writes T.

The buffer FormatSwapping creates for the other format of a tensor, which
the context records in swap_buffers, needs only 1: it is read only once a
write in its loop moves the tensor into it, so the value of the creation is
never read, and storage from an earlier iteration serves as well.

An elementwise map T[idxs] = e(S[...]...), such as a transpose
T[idxs] = S[permuted idxs] or a mask T[idxs] = S[idxs] != fill, or a custom
constructor T = f(S...) in a loop is moved right before the loop when

    1. the loop does not define any S,
    2. it is the only statement of the loop which defines T, so T is created
       outside the loop, and
    3. T is not live on entry to the loop.

Elementwise maps and custom constructors have no side effects, so one may
move out of a branch.
Statements are moved one loop at a time until none moves, so they move out of
nested loops too, and a transpose moves once the allocation of what it writes
has.
"""

from __future__ import annotations

from collections.abc import Mapping

from finch.algebra import ffuncs
from finch.compile import size
from finch.symbolic.dataflow import BasicBlock

from ...ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Body,
    Call,
    CustomConstructor,
    Einsum,
    Expression,
    Function,
    Literal,
    Node,
)
from ..core_analyze.liveness_analysis import (
    LivenessAnalysis,
    get_definitions_in_stmt,
    get_variables_in_expr,
)
from ..core_analyze.loop_analysis import Loop, compute_loop_info
from ..passes import Pass, GlamPassContext


def _statements(loop: Loop) -> list[Node]:
    return [statement for block in loop.blocks for statement in block.statements]


def _definitions(loop: Loop) -> list[Alias]:
    """The aliases loop defines, once per definition."""
    return [
        alias
        for statement in _statements(loop)
        for alias in get_definitions_in_stmt(statement)
    ]


def _is_size_query(arg: Expression, loop: Loop) -> bool:
    """Whether arg is the size of a tensor which loop does not create."""
    match arg:
        case Call(Literal(op), (Alias() as tns, Literal())) if op is size:
            return not any(
                isinstance(statement, Allocation) and statement.tns == tns
                for statement in _statements(loop)
            )
        case _:
            return False


def _is_invariant(arg: Expression, loop: Loop) -> bool:
    """Whether the extent arg is the same in every iteration of loop."""
    return _is_size_query(arg, loop) or not get_variables_in_expr(arg) & set(
        _definitions(loop)
    )


def _extent_definitions(
    args: tuple[Expression, ...], loop: Loop, live_in: Mapping[Alias, bool]
) -> list[Einsum] | None:
    """The definitions in loop of the extents args, which move with their
    allocation, or None if an extent keeps the allocation in loop. An extent
    which is not invariant moves when it is a scalar whose only definition in
    loop is a size query."""
    definitions: list[Einsum] = []
    for arg in args:
        if _is_invariant(arg, loop):
            continue
        match arg:
            case Access(Alias() as alias, ()) if alias not in live_in:
                writes = [
                    statement
                    for statement in _statements(loop)
                    if alias in get_definitions_in_stmt(statement)
                ]
            case _:
                return None
        match writes:
            case [Einsum(Literal(op), _, (), query) as definition] if (
                op is ffuncs.overwrite and _is_size_query(query, loop)
            ):
                definitions.append(definition)
            case _:
                return None
    return definitions


def _is_elementwise_map(statement: Node) -> bool:
    """Whether statement writes each entry of a tensor from the entries of
    other tensors at the same indices, reducing over none. Copies in storage
    order are not, and stay where they are."""
    match statement:
        case Einsum(Literal(op), tns, idxs, Access(_, source_idxs)) if (
            source_idxs == idxs
        ):
            return False
        case Einsum(Literal(op), tns, idxs, arg):
            return (
                op is ffuncs.overwrite
                and len(idxs) > 0
                and len(set(idxs)) == len(idxs)
                and arg.get_idxs() == set(idxs)
                and tns not in get_variables_in_expr(arg)
            )
        case _:
            return False


def _invariant_sources(statement: Node) -> tuple[Alias, ...] | None:
    """The tensors an elementwise map or custom constructor reads, or None
    for the other statements."""
    match statement:
        case Einsum(_, _, _, arg) if _is_elementwise_map(statement):
            return tuple(get_variables_in_expr(arg))
        case CustomConstructor(_, _, args):
            return tuple(
                dict.fromkeys(
                    variable for arg in args for variable in get_variables_in_expr(arg)
                )
            )
        case _:
            return None


def _preheader(loop: Loop) -> BasicBlock:
    """The block the loop is entered from."""
    (preheader,) = (
        block for block in loop.header.predecessors if not loop.contains(block)
    )
    return preheader


def move_to_preheaders(
    program: Function, context: GlamPassContext, hoisted: Mapping[str, list[Node]]
) -> Function:
    """Move the statements of hoisted to the end of the blocks whose ids
    key them, and rebuild the CFG of the context."""
    moved = {id(statement) for statements in hoisted.values() for statement in statements}
    # Each block drops the statements hoisted out of it, and we append the
    # statements that were hoisted into it.
    cfg = context.cfg.map_blocks(
        lambda block: [
            *(statement for statement in block.statements if id(statement) not in moved),
            *hoisted.get(block.id, []),
        ]
    )
    program = Function(program.name, program.args, Body(cfg.rebuild()))
    context.rebuild_cfg(program)
    return program


class LoopInvariantCodeMotion(Pass[Function]):
    """Pass that moves tensor creations, elementwise maps and custom
    constructors out of the loops they do not depend on."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        while True:
            hoisted = self._hoisted(context)
            if not hoisted:
                return program
            program = move_to_preheaders(program, context, hoisted)

    @staticmethod
    def _hoisted(context: GlamPassContext) -> dict[str, list[Node]]:
        """The statements to move out of their innermost loop, keyed by the id
        of the preheader of that loop."""
        cfg = context.cfg
        loop_info = compute_loop_info(cfg)
        liveness = LivenessAnalysis(cfg)
        liveness.analyze()
        hoisted: dict[str, list[Node]] = {}
        swap_buffers = context.swap_buffers
        # An extent may size several allocations, but moves once.
        moved_ids: set[int] = set()
        for block in cfg.reverse_postorder():
            for statement in block.statements:
                loop = loop_info.get_loop_for_stmt(statement)
                if loop is None:
                    continue
                # In a backward analysis the output state holds at the start of
                # the block, and the input state at its end.
                live_in = liveness.output_states.get(loop.header.id, {})
                definitions = _definitions(loop)
                match statement:
                    case Allocation(tns, args) if (
                        tns not in live_in or tns in swap_buffers
                    ):
                        if (
                            tns not in swap_buffers
                            and tns in liveness.input_states[block.id]
                            and definitions.count(tns) > 1
                        ):
                            continue
                        extents = _extent_definitions(args, loop, live_in)
                        if extents is None:
                            continue
                        moved = [e for e in extents if id(e) not in moved_ids]
                        moved_ids.update(id(e) for e in moved)
                        hoisted.setdefault(_preheader(loop).id, []).extend(
                            (*moved, statement)
                        )
                    case Einsum(_, tns, _, _) | CustomConstructor(tns, _, _) if (
                        sources := _invariant_sources(statement)
                    ) is not None:
                        if (
                            not set(sources) & set(definitions)
                            and definitions.count(tns) == 1
                            and tns not in live_in
                        ):
                            hoisted.setdefault(_preheader(loop).id, []).append(statement)
        return hoisted
