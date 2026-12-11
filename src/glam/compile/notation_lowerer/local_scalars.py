"""Keep the 0-d tensors a kernel accesses inside its loops in local scalars.

Finch reads and writes the value of a 0-d ElementLevel tensor in memory on
every iteration of a loop, which keeps a reduction into it, such as a count,
from running at the speed of the loop. A Finch.Scalar is kept in a local
variable instead. Each such tensor A of a kernel is given a local scalar a,
a Temp0D argument, which Finch.jl gets as a Finch.Scalar, and every access
of A is redirected to a:

    a .= fill; a[] = A[]      (copy in, if the kernel may read A first)
    ... loops on a ...
    A .= fill; A[] = a[]      (copy out, if the kernel writes A and returns it)
"""

from __future__ import annotations

from dataclasses import dataclass

from finch import finch_notation as ntn
from finch.algebra import TensorFType, ffuncs, is_dynamic
from finch.symbolic import PostWalk, PreOrderDFS, Rewrite
from finch.tensor import (
    ElementLevelFType,
    FiberTensorFType,
    ScalarFType,
    Temp0DFType,
)

_OVERWRITE = ntn.Literal(ffuncs.overwrite)


def local_scalar_ftype(tns_ftype: TensorFType) -> Temp0DFType | None:
    """The type of the local scalar of a 0-d tensor of tns_ftype, or None if
    tns_ftype is not a 0-d tensor with a static fill."""
    match tns_ftype:
        case Temp0DFType():
            return None
        case ScalarFType():
            pass
        case FiberTensorFType() if isinstance(tns_ftype.lvl_t, ElementLevelFType):
            pass
        case _:
            return None
    fill = tns_ftype.fill_type
    if is_dynamic(fill):
        return None
    return Temp0DFType(ElementLevelFType(fill_type=fill))


def accessed_in_loop(slot: ntn.Slot, stmts: tuple[ntn.NotationNode, ...]) -> bool:
    """Whether slot is accessed inside a loop of stmts."""
    return any(
        isinstance(node, ntn.Access) and node.tns == slot
        for stmt in stmts
        for loop in PreOrderDFS(stmt)
        if isinstance(loop, ntn.Loop)
        for node in PreOrderDFS(loop.body)
    )


def _touches(node: ntn.NotationNode, slot: ntn.Slot) -> bool:
    match node:
        case ntn.Access(tns, _, _) | ntn.Declare(tns, _, _, _) | ntn.Freeze(
            tns, _
        ) | ntn.Thaw(tns, _):
            return tns == slot
    return False


def _reads_before_declaring(slot: ntn.Slot, stmts: tuple[ntn.NotationNode, ...]) -> bool:
    """Whether stmts may use the value slot holds on entry: the first node of
    stmts touching slot does not declare it."""
    for stmt in stmts:
        for node in PreOrderDFS(stmt):
            if _touches(node, slot):
                return not isinstance(node, ntn.Declare)
    return False


def _writes(slot: ntn.Slot, stmts: tuple[ntn.NotationNode, ...]) -> bool:
    return any(
        isinstance(node, ntn.Declare | ntn.Thaw) and node.tns == slot
        or isinstance(node, ntn.Access)
        and node.tns == slot
        and isinstance(node.mode, ntn.Update)
        for stmt in stmts
        for node in PreOrderDFS(stmt)
    )


def _copy(
    dst: ntn.Slot, src: ntn.Slot, fill: ntn.Literal
) -> tuple[ntn.NotationStatement, ...]:
    """dst .= fill; dst[] = src[]."""
    return (
        ntn.Declare(dst, fill, _OVERWRITE, ()),
        ntn.Increment(
            ntn.Access(dst, ntn.Update(_OVERWRITE), ()),
            ntn.Unwrap(ntn.Access(src, ntn.Read(), ())),
        ),
        ntn.Freeze(dst, _OVERWRITE),
    )


@dataclass(frozen=True)
class Localized:
    """stmts with the accesses of outer redirected to the local scalar
    local, and the copies in and out of it."""

    stmts: tuple[ntn.NotationStatement, ...]
    prologue: tuple[ntn.NotationStatement, ...]
    epilogue: tuple[ntn.NotationStatement, ...]


def localize(
    outer: ntn.Slot,
    local: ntn.Slot,
    stmts: tuple[ntn.NotationStatement, ...],
    returned: bool,
) -> Localized:
    """Redirect every access of the 0-d tensor of outer in stmts to the local
    scalar of local. Its value is copied in if stmts may read it first, and
    copied back out if stmts write it and the kernel returns it."""
    fill = ntn.Literal(local.type.fill_type.value)

    def redirect(node):
        if isinstance(node, ntn.Slot) and node == outer:
            return local
        return None

    rewritten = tuple(Rewrite(PostWalk(redirect))(stmt) for stmt in stmts)
    prologue = (
        _copy(local, outer, fill) if _reads_before_declaring(local, rewritten) else ()
    )
    epilogue = (
        _copy(outer, local, fill) if returned and _writes(local, rewritten) else ()
    )
    return Localized(rewritten, prologue, epilogue)
