"""
Guard loop bodies on tensor reads that make them a no-op.

A read inside a loop nest that does not use the index of its immediately
enclosing loop is invariant there. If interpreting the body of the innermost
loop the read depends on, with the read set to its tensor's fill, shows that
every write in the body is a no-op, then the body only does work when the
read differs from the fill. The body is then wrapped in if read != fill.

Otherwise the body is interpreted assuming read != fill. That only gives
concrete values to comparisons of the read with its fill, and to the read
itself when it is boolean. If every write is then a no-op, the body is
wrapped in if read == fill.
"""

from __future__ import annotations

import numpy as np
from finch import finch_notation as ntn
from finch.algebra import ffuncs, is_dynamic, is_identity
from finch.algebra.fill import AbstractFill
from finch.symbolic import Chain, Fixpoint, PostOrderDFS, PostWalk, Rewrite
from finch.tensor import ShortCircuitScalarFType
from finch.symbolic.simplification import (
    annihilate,
    drop_identities,
    fold_literals,
)

from ..passes import Pass, NotationPassContext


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


_NOT_EQUAL_OPS = (ffuncs.ne, ffuncs.not_equal)
_EQUAL_OPS = (ffuncs.eq, ffuncs.equal)


def _assume_not_fill(node, read, fill):
    """Fold what node knows about read when read != fill."""

    def is_fill(x):
        return isinstance(x, ntn.Literal) and x.val == fill.val

    def fold_comparison(x):
        match x:
            case ntn.Call(ntn.Literal(op), (a, b)) if (
                a == read and is_fill(b) or b == read and is_fill(a)
            ):
                if op in _NOT_EQUAL_OPS:
                    return ntn.Literal(True)
                if op in _EQUAL_OPS:
                    return ntn.Literal(False)
        return None

    node = Rewrite(PostWalk(fold_comparison))(node)
    if isinstance(fill.val, (bool, np.bool_)):
        node = _substitute(node, read, ntn.Literal(not fill.val))
    return node


def _is_scratch(tns):
    """Whether tns is a short-circuit scalar, which only lives inside the
    kernel."""
    return isinstance(tns.result_type, ShortCircuitScalarFType)


def _read_scalars(node, scalars):
    """Replace the reads of the scratch scalars in scalars with their values."""

    def read(x):
        match x:
            case ntn.Unwrap(ntn.Access(tns, ntn.Read(), ())) if tns in scalars:
                return scalars[tns]
        return None

    return Rewrite(PostWalk(read))(node)


def _is_noop(stmt, assume, scalars):
    """
    Whether stmt writes nothing that outlives the kernel, after assume
    rewrites its expressions. scalars holds the values of the scratch scalars
    stmt may read, and is updated by the scratch scalars stmt resets.
    """
    match stmt:
        case ntn.Block(bodies):
            return all(_is_noop(body, assume, scalars) for body in bodies)
        case ntn.Loop(_, _, body):
            # The loop may not run, so its resets are not known after it.
            return _is_noop(body, assume, dict(scalars))
        case ntn.If(cond, body):
            cond = _simplify(_read_scalars(assume(cond), scalars))
            return cond == ntn.Literal(False) or _is_noop(
                body, assume, dict(scalars)
            )
        case ntn.Declare(tns, init, _, _) if _is_scratch(tns):
            scalars[tns] = init
            return True
        case ntn.Freeze(tns, _) | ntn.Thaw(tns, _) if _is_scratch(tns):
            return True
        case ntn.Increment(ntn.Access(_, ntn.Update(op), _), rhs):
            # Finch may omit an init_write store of the fill, so the identity
            # check covers init_write too.
            rhs = _simplify(_read_scalars(assume(rhs), scalars))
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


def _guard_cond(read, body, bound, guarded):
    """The condition under which body does work, or None."""
    access = read.arg
    idx_vars = {
        node
        for idx in access.idxs
        for node in PostOrderDFS(idx)
        if isinstance(node, ntn.Variable)
    }
    if read in guarded or not idx_vars <= bound:
        return None
    fill = _static_fill(read)
    if fill is None or _modifies(body, access.tns):
        return None
    if _is_noop(body, lambda x: _substitute(x, read, fill), {}):
        return ntn.Call(ntn.Literal(ffuncs.ne), (read, fill))
    if _is_noop(body, lambda x: _assume_not_fill(x, read, fill), {}):
        return ntn.Call(ntn.Literal(ffuncs.eq), (read, fill))
    return None


def _guard_body(body, bound, guarded):
    """Guard body, the region directly under a loop, and its inner loops."""
    guards = {}
    for read in _loop_reads(body):
        if read not in guards:
            cond = _guard_cond(read, body, bound, guarded)
            if cond is not None:
                guards[read] = cond
    body = _insert(body, bound, guarded | frozenset(guards))
    for cond in reversed(guards.values()):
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

    def run(self, program: ntn.Function, context: NotationPassContext) -> ntn.Function:
        return insert_loop_guards(program)
