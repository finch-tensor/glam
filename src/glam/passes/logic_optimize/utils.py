"""Helpers shared by the Logic IR optimization passes."""

from __future__ import annotations

from collections.abc import Callable

from ...ir.logic_nodes import Function, IfElse, LogicNode, Plan, While


def map_plans(node: LogicNode, f: Callable[[Plan], Plan]) -> LogicNode:
    """Replace each plan in ``node`` with ``f(plan)``."""
    match node:
        case Plan():
            return f(node)
        case Function(name, args, bodies):
            return Function(name, args, tuple(map_plans(body, f) for body in bodies))
        case While(cond, bodies):
            return While(cond, tuple(map_plans(body, f) for body in bodies))
        case IfElse(cond, if_bodies, else_bodies):
            return IfElse(
                cond,
                tuple(map_plans(body, f) for body in if_bodies),
                tuple(map_plans(body, f) for body in else_bodies),
            )
        case _:
            return node
