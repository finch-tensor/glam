"""Rewrite queries which fold a reduction into the alias they write as
in-place ``QueryInto`` updates.

A query of the form

    X[idxs] = MapJoin(op, Table(X, idxs), Aggregate(op, identity, arg, red))

folds ``arg`` into ``X`` with ``op``, so it becomes ``X[idxs] <<op>>= arg``.
"""

from __future__ import annotations

from typing import Any, cast

from finch.algebra import is_commutative, is_identity

from ...ir.logic_nodes import (
    Aggregate,
    Field,
    Function,
    Literal,
    LogicNode,
    MapJoin,
    Plan,
    Query,
    QueryInto,
    Table,
)
from ..passes import Pass, PassContext
from .utils import map_plans


def _is_inplace(
    lhs: Table, tbl: Table, op: Any, agg_op: Any, init: Any, red: tuple[Field, ...]
) -> bool:
    """
    Folding into X with op is only the same as combining X with an aggregate
    if the aggregate reduces with op and starts from the identity of op.
    QueryInto reduces the fields of arg that lhs lacks, so a reduction over a
    field of lhs would instead be broadcast.
    """
    return (
        tbl == lhs
        and agg_op == op
        and is_identity(op.ftype, init)
        and not set(red) & set(lhs.idxs)
    )


def convert_query_into(plan: Plan) -> Plan:
    bodies: list[LogicNode] = []
    for body in plan.bodies:
        match body:
            case Query(
                Table() as lhs,
                MapJoin(
                    Literal(op) as op_lit,
                    (Table() as tbl, Aggregate(Literal(agg_op), Literal(init), arg, red)),
                ),
            ) if _is_inplace(lhs, tbl, op, agg_op, init, red):
                body = QueryInto(lhs, op_lit, arg)
            case Query(
                Table() as lhs,
                MapJoin(
                    Literal(op) as op_lit,
                    (Aggregate(Literal(agg_op), Literal(init), arg, red), Table() as tbl),
                ),
            ) if _is_inplace(
                lhs, tbl, op, agg_op, init, red
            ) and is_commutative(op.ftype):
                body = QueryInto(lhs, op_lit, arg)
        bodies.append(body)
    return Plan(tuple(bodies)) if tuple(bodies) != plan.bodies else plan


class QueryIntoConversionPass(Pass[Function]):
    def run(self, program: Function, context: PassContext) -> Function:
        return cast(Function, map_plans(program, convert_query_into))
