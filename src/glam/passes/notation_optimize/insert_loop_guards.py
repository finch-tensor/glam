"""
Guard loop bodies on tensor reads that make them a no-op.

A read inside a loop nest that does not use the index of its immediately
enclosing loop is invariant there. If interpreting the body of the innermost
loop the read depends on, with the read set to its tensor's fill, shows that
every write in the body is a no-op, then the body only does work when the
read differs from the fill. The body is then wrapped in if read != fill.
"""

from __future__ import annotations

from finch import finch_notation as ntn
from finch.algebra import ffuncs, is_dynamic, is_identity
from finch.algebra.fill import AbstractFill
from finch.symbolic import Chain, Fixpoint, PostOrderDFS, PostWalk, Rewrite
from finch.symbolic.simplification import (
    annihilate,
    drop_identities,
    fold_literals,
)

from ..passes import Pass, PassContext


def _fold_where(node):
    """Fold where(true, a, b) to a and where(false, a, b) to b."""
    match node:
        case ntn.Call(ntn.Literal(op), (ntn.Literal(cond), a, b)) if (
            op is ffuncs.where
        ):
            return a if cond else b
    return None


def _fold_static_literals(node):
    """Fold literal calls, leaving fill-wrapped literals alone."""
    match node:
        case ntn.Call(_, args) if any(
            isinstance(arg, ntn.Literal) and isinstance(arg.val, AbstractFill)
            for arg in args
        ):
            return None
    return fold_literals(node)


_simplify = Rewrite(
    Fixpoint(
        PostWalk(
            Chain([_fold_where, annihilate, drop_identities, _fold_static_literals])
        )
    )
)


def _substitute(node, target, val):
    """Replace every occurrence of target in node with val."""
    return Rewrite(PostWalk(lambda x: val if x == target else None))(node)


def _is_noop(stmt, read, fill):
    """Whether stmt writes nothing when read equals fill."""
    match stmt:
        case ntn.Block(bodies):
            return all(_is_noop(body, read, fill) for body in bodies)
        case ntn.Loop(_, _, body):
            return _is_noop(body, read, fill)
        case ntn.If(cond, body):
            cond = _simplify(_substitute(cond, read, fill))
            return cond == ntn.Literal(False) or _is_noop(body, read, fill)
        case ntn.Increment(ntn.Access(_, ntn.Update(op), _), rhs):
            # Finch may omit an init_write store of the fill, so the identity
            # check covers init_write too.
            rhs = _simplify(_substitute(rhs, read, fill))
            return isinstance(rhs, ntn.Literal) and is_identity(
                op.result_type, rhs.val
            )
    return False


def _modifies(stmt, tns):
    for node in PostOrderDFS(stmt):
        match node:
            case ntn.Declare(t, _, _, _) | ntn.Thaw(t, _) if t == tns:
                return True
            case ntn.Increment(ntn.Access(t, _, _), _) if t == tns:
                return True
    return False


def _loop_reads(stmt, in_loop=False):
    """Yield the tensor reads of stmt that sit inside a loop of stmt."""
    match stmt:
        case ntn.Loop(_, _, body):
            yield from _loop_reads(body, True)
        case ntn.Block(bodies):
            for body in bodies:
                yield from _loop_reads(body, in_loop)
        case ntn.If(_, body):
            yield from _loop_reads(body, in_loop)
        case ntn.Increment(_, rhs) if in_loop:
            for node in PostOrderDFS(rhs):
                match node:
                    case ntn.Unwrap(ntn.Access(_, ntn.Read(), _)):
                        yield node


def _static_fill(read):
    fill = read.arg.tns.result_type.fill_value
    if is_dynamic(fill):
        return None
    return ntn.Literal(fill.value)


def _is_guard(read, body, bound, guarded):
    """Whether body can be guarded by read != fill."""
    access = read.arg
    idx_vars = {
        node
        for idx in access.idxs
        for node in PostOrderDFS(idx)
        if isinstance(node, ntn.Variable)
    }
    if read in guarded or not idx_vars <= bound:
        return False
    fill = _static_fill(read)
    return (
        fill is not None
        and not _modifies(body, access.tns)
        and _is_noop(body, read, fill)
    )


def _guard_body(body, bound, guarded):
    """Guard body, the region directly under a loop, and its inner loops."""
    guards = []
    for read in _loop_reads(body):
        if read not in guards and _is_guard(read, body, bound, guarded):
            guards.append(read)
    body = _insert(body, bound, guarded | frozenset(guards))
    for read in reversed(guards):
        cond = ntn.Call(ntn.Literal(ffuncs.ne), (read, _static_fill(read)))
        body = ntn.If(cond, body)
    return body


def _insert(stmt, bound, guarded):
    match stmt:
        case ntn.Loop(idx, ext, body):
            return ntn.Loop(idx, ext, _guard_body(body, bound | {idx}, guarded))
        case ntn.Block(bodies):
            return ntn.Block(tuple(_insert(body, bound, guarded) for body in bodies))
        case ntn.If(cond, body):
            return ntn.If(cond, _insert(body, bound, guarded))
    return stmt


def insert_loop_guards(func: ntn.Function) -> ntn.Function:
    """Guard the loop bodies of func on reads that make them a no-op."""
    match func.body:
        case ntn.Block(bodies):
            body = ntn.Block(
                tuple(
                    _guard_body(stmt, frozenset(), frozenset())
                    if isinstance(stmt, ntn.Loop)
                    else stmt
                    for stmt in bodies
                )
            )
        case ntn.Loop():
            body = _guard_body(func.body, frozenset(), frozenset())
        case _:
            return func
    return ntn.Function(func.name, func.args, body)


class InsertLoopGuardsPass(Pass[ntn.Function]):
    """Pass that guards loop bodies on reads that make them a no-op."""

    def run(self, program: ntn.Function, context: PassContext) -> ntn.Function:
        return insert_loop_guards(program)
