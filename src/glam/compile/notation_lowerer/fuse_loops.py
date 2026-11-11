"""Fuse adjacent loops of a lowered kernel into one loop.

Two loops over the same extent fuse when neither updates a tensor the other
accesses, as each then runs the same, whether interleaved or not. The
declares, thaws and freezes between them move above the first loop when
they do not touch its tensors. For example,

    level[i] or_= mul(frontier[i], level_idx[])
    visited[i] logical_or= frontier[i]

lowers to one loop over i, which reads frontier once per entry. The bodies
of a fused loop are fused in turn, so loop nests fuse level by level.
"""

from __future__ import annotations

from functools import partial

from finch import finch_notation as ntn
from finch.symbolic import PostOrderDFS, PostWalk, Rewrite

# The statements which only set the mode of a tensor.
_MODE_CHANGES = (ntn.Declare, ntn.Thaw, ntn.Freeze)


def accessed_slots(stmt: ntn.NotationStatement) -> set[ntn.Slot]:
    return {node for node in PostOrderDFS(stmt) if isinstance(node, ntn.Slot)}


def updated_slots(stmt: ntn.NotationStatement) -> set[ntn.Slot]:
    """The slots stmt writes or changes the mode of."""
    updated = set()
    for node in PostOrderDFS(stmt):
        match node:
            case ntn.Access(slot, ntn.Update(), _):
                updated.add(slot)
            case ntn.Declare(slot) | ntn.Thaw(slot) | ntn.Freeze(slot):
                updated.add(slot)
    return updated


def independent(
    first: ntn.NotationStatement, second: ntn.NotationStatement
) -> bool:
    """Whether neither statement updates a tensor the other accesses."""
    return not (
        updated_slots(first) & accessed_slots(second)
        or updated_slots(second) & accessed_slots(first)
    )


def _rename_variable(
    old: ntn.Variable, new: ntn.Variable, node: ntn.NotationNode
) -> ntn.NotationNode | None:
    return new if node == old else None


def body_statements(stmt: ntn.NotationStatement) -> tuple[ntn.NotationStatement, ...]:
    if isinstance(stmt, ntn.Block):
        return stmt.bodies
    return (stmt,)


def fuse(first: ntn.Loop, second: ntn.Loop) -> ntn.Loop:
    """The loop running the body of first, then that of second, per index."""
    renamed = Rewrite(PostWalk(partial(_rename_variable, second.idx, first.idx)))(
        second.body
    )
    bodies = fuse_loops((*body_statements(first.body), *body_statements(renamed)))
    body = bodies[0] if len(bodies) == 1 else ntn.Block(bodies)
    return ntn.Loop(first.idx, first.ext, body)


def fusion_start(
    stmts: list[ntn.NotationStatement], loop: ntn.Loop
) -> int | None:
    """The position of the loop of stmts which loop fuses into: the last loop,
    if only mode changes independent of it follow it."""
    k = len(stmts) - 1
    while k >= 0 and isinstance(stmts[k], _MODE_CHANGES):
        k -= 1
    if k < 0 or not isinstance(stmts[k], ntn.Loop):
        return None
    first = stmts[k]
    if first.ext != loop.ext or not independent(first, loop):
        return None
    if not all(independent(first, stmt) for stmt in stmts[k + 1 :]):
        return None
    return k


def fuse_loops(
    stmts: tuple[ntn.NotationStatement, ...],
) -> tuple[ntn.NotationStatement, ...]:
    """stmts with each loop fused into the loop before it, where it can be."""
    fused: list[ntn.NotationStatement] = []
    for stmt in stmts:
        if not isinstance(stmt, ntn.Loop):
            fused.append(stmt)
            continue
        k = fusion_start(fused, stmt)
        if k is None:
            fused.append(stmt)
            continue
        loop = fused[k]
        fused = [*fused[:k], *fused[k + 1 :], fuse(loop, stmt)]
    return tuple(fused)
