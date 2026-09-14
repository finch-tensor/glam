"""Analyses of compiled Finch programs used by GLAM runtimes."""

from __future__ import annotations

from functools import partial
from typing import Any

import finch.finch_notation.nodes as ntn
from finch.algebra.ffuncs import make_tuple
from finch.symbolic import PostWalk, Rewrite, TermTree


def _alias_rule(node: Any, *, found: set[str]) -> None:
    match node:
        case ntn.Unpack(ntn.Slot(name, _), ntn.Variable(rhs_name, _)) if rhs_name in found:
            found.add(name)
    return None


def _aliases(func: ntn.Function, arg: ntn.Variable) -> set[str]:
    found = {arg.name}
    Rewrite(PostWalk(partial(_alias_rule, found=found)))(func.body)
    return found


def _references(node: Any, names: set[str]) -> bool:
    if isinstance(node, (ntn.Variable, ntn.Slot)):
        return node.name in names
    return isinstance(node, TermTree) and any(
        _references(child, names) for child in node.children
    )


def _reset_before_read(node: Any, names: set[str]) -> bool | None:
    match node:
        case ntn.Block(bodies):
            for body in bodies:
                result = _reset_before_read(body, names)
                if result is not None:
                    return result
            return None
        case ntn.If(cond, body):
            return False if _references(cond, names) else _reset_before_read(body, names)
        case ntn.IfElse(cond, then_body, else_body):
            if _references(cond, names):
                return False
            left = _reset_before_read(then_body, names)
            right = _reset_before_read(else_body, names)
            return (
                True
                if left is True and right is True
                else (False if False in (left, right) else None)
            )
        case ntn.Loop(_, extent, body):
            if _references(extent, names):
                return False
            return False if _reset_before_read(body, names) is False else None
        case ntn.Assign(_, ntn.Dimension()) | ntn.Unpack():
            return None
        case ntn.Declare(tns, _, _, _) if isinstance(tns, (ntn.Variable, ntn.Slot)):
            return True if tns.name in names else None
        case _:
            return False if _references(node, names) else None


def reset_positions(func: ntn.Function) -> frozenset[int]:
    """Return formal-argument positions reset before their first read."""
    return frozenset(
        i
        for i, arg in enumerate(func.args)
        if _reset_before_read(func.body, _aliases(func, arg))
    )


def _return_rule(node: Any, *, returned: list[tuple[Any, ...] | None]) -> None:
    match node:
        case ntn.Return(ntn.Call(ntn.Literal(op), values)) if op == make_tuple:
            returned.append(values)
        case ntn.Return(ntn.Variable() as value):
            returned.append((value,))
        case ntn.Return():
            returned.append(None)
    return None


def return_positions(func: ntn.Function) -> tuple[int, ...]:
    """Return the formal-argument positions returned by a Julia kernel."""
    positions = {arg.name: i for i, arg in enumerate(func.args)}
    returned: list[tuple[Any, ...] | None] = []
    Rewrite(PostWalk(partial(_return_rule, returned=returned)))(func.body)
    if len(returned) != 1 or returned[0] is None:
        raise ValueError("Julia kernels must contain one concrete return")
    values = returned[0]
    if not all(
        isinstance(value, ntn.Variable) and value.name in positions for value in values
    ):
        raise ValueError("Julia kernels must return formal arguments")
    return tuple(positions[value.name] for value in values)
