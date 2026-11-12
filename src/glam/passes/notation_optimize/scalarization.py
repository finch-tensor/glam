"""Read each entry a loop body reads more than once into a scalar, e.g. the
fused loop

    for i = 1:n
        level[i] |= frontier[i] * level_idx[]
        if !isequal(frontier[i], false)
            visited[i] |= frontier[i]
        end
    end

becomes

    for i = 1:n
        let _frontier = frontier[i]
            level[i] |= _frontier * level_idx[]
            if !isequal(_frontier, false)
                visited[i] |= _frontier
            end
        end
    end

so the entry is looked up once per iteration. An entry is bound in the
innermost loop over one of its indices when its body reads it at least
twice, nested loops included, as no loop nested in it is over an index of
the entry. Entries read without indices are not bound. A read tensor is
frozen, so its entries hold throughout the body.
"""

from __future__ import annotations

from collections import Counter
from functools import partial

from finch import finch_notation as ntn
from finch.symbolic import PostOrderDFS, PostWalk, Rewrite, TermTree, gensym

from ...backend.notation_nodes import Let
from ..passes import NotationPassContext, Pass


def body_reads(body: ntn.NotationNode) -> list[ntn.Unwrap]:
    """The reads of tensor entries in body, once per read."""
    match body:
        case ntn.Unwrap(ntn.Access(_, ntn.Read(), idxs)) if idxs:
            return [body]
    if not isinstance(body, TermTree):
        return []
    return [read for child in body.children for read in body_reads(child)]


def repeated_reads(loop: ntn.Loop) -> list[ntn.Unwrap]:
    """The reads loop's body makes at least twice of entries at its index,
    and at the indices of no loop nested in it."""
    nested = {
        node.idx for node in PostOrderDFS(loop.body) if isinstance(node, ntn.Loop)
    }
    counts = Counter(
        read
        for read in body_reads(loop.body)
        if loop.idx in read.arg.idxs and not nested & set(read.arg.idxs)
    )
    return [read for read, count in counts.items() if count > 1]


def _replace(
    read: ntn.Unwrap, var: ntn.Variable, node: ntn.NotationNode
) -> ntn.NotationNode | None:
    return var if node == read else None


def bind(read: ntn.Unwrap, body: ntn.NotationStatement) -> Let:
    """body reading read once, into a scalar."""
    slot = read.arg.tns
    var = ntn.Variable(gensym(f"_{slot.name}"), slot.result_type.element_type)
    return Let(var, read, Rewrite(PostWalk(partial(_replace, read, var)))(body))


def scalarize_loop(
    node: ntn.NotationNode,
) -> ntn.NotationNode | None:
    if not isinstance(node, ntn.Loop):
        return None
    reads = repeated_reads(node)
    if not reads:
        return None
    body = node.body
    for read in reads:
        body = bind(read, body)
    return ntn.Loop(node.idx, node.ext, body)


class Scalarization(Pass[ntn.Function]):
    """Pass that reads repeated entries of a loop body into scalars."""

    def run(
        self, program: ntn.Function, context: NotationPassContext
    ) -> ntn.Function:
        return Rewrite(PostWalk(scalarize_loop))(program)
