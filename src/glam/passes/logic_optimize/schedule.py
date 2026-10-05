"""Optimize the Finch Logic plans of a Logic IR program with the scheduler."""

from __future__ import annotations

import numpy as np
from finch.algebra import AbstractFill, StaticFill, TensorFType, TupleFType, ftype
from finch.codegen import NumpyBufferFType
from finch.tensor import BufferizedNDArrayFType

from ...backend.scheduler import SCHEDULE_GLAM, PlanFTypes
from ...ir.glam_op import infer_eager_fill
from ...ir.logic_nodes import (
    Alias,
    EagerQuery,
    Field,
    ForLoop,
    Function,
    IfElse,
    Literal,
    LogicExpression,
    LogicNode,
    MapJoin,
    Plan,
    Produces,
    Query,
    Table,
    While,
    plan_arguments,
)
from ..logic_analyze.fill_analysis import FillAnalysisPass
from ..passes import Pass, PassContext


class FinchLogicSchedulePass(Pass[Function]):
    """Pass that replaces each plan with the plan the scheduler optimizes it to.

    Each plan is scheduled with the ftypes of its arguments, whose fills are
    those ``FillAnalysisPass`` expects, so the fills the scheduler gives the
    tensors it introduces are derived from the analyzed fills. The result is
    the ftypes the scheduler gave the aliases of each optimized plan, keyed by
    ``id(plan)``.
    """

    def run(self, program: Function, context: PassContext) -> Function:
        if context.args is None:
            raise ValueError("FinchLogicSchedulePass needs runtime arguments")
        scheduler = _PlanScheduler(
            dict(zip(program.args, (arg.ftype for arg in context.args), strict=True)),
            context.get_result(FillAnalysisPass),
        )
        scheduled = Function(
            program.name, program.args, scheduler.schedule_bodies(program.bodies)
        )
        context.set_result(self, scheduler.plan_ftypes)
        return scheduled


class _PlanScheduler:
    def __init__(
        self,
        tensor_ftypes: dict[Alias, TensorFType],
        plan_argument_fills: dict[int, dict[Alias, AbstractFill]],
    ):
        # The ftype of each alias defined so far. Statements are visited in
        # program order, so an alias is defined before the plans that read it.
        self.tensor_ftypes = tensor_ftypes
        self.plan_argument_fills = plan_argument_fills
        self.plan_ftypes: PlanFTypes = {}

    def schedule_bodies(self, bodies: tuple[LogicNode, ...]) -> tuple[LogicNode, ...]:
        return tuple(self.schedule_node(body) for body in bodies)

    def schedule_node(self, node: LogicNode) -> LogicNode:
        match node:
            case Plan():
                return self._schedule_plan(node)
            case EagerQuery(Table(Alias() as alias, idxs), rhs):
                self.tensor_ftypes[alias] = self._eager_ftype(rhs, len(idxs))
                return node
            case While(cond, bodies):
                return While(cond, self.schedule_bodies(bodies))
            case ForLoop(index, iterable, bodies):
                return ForLoop(index, iterable, self.schedule_bodies(bodies))
            case IfElse(cond, if_bodies, else_bodies):
                return IfElse(
                    cond,
                    self.schedule_bodies(if_bodies),
                    self.schedule_bodies(else_bodies),
                )
            case _:
                return node

    def _schedule_plan(self, plan: Plan) -> Plan:
        fills = self.plan_argument_fills.get(id(plan), {})
        arguments = {}
        for alias in plan_arguments(plan):
            argument_ftype = self.tensor_ftypes[alias]
            if alias in fills:
                argument_ftype = argument_ftype.with_fill(fills[alias])
            arguments[alias] = argument_ftype
        scheduled, ftypes = SCHEDULE_GLAM(plan, arguments)

        # The scheduler matches produced tensors to outputs by position, and
        # produces the source of an output it finds to be a copy in place of
        # the output itself. GLAM binds plan results by name, so restore the
        # copies of renamed outputs.
        (produces,) = (body for body in plan.bodies if isinstance(body, Produces))
        *bodies, scheduled_produces = scheduled.bodies
        for output, produced in zip(
            produces.args, scheduled_produces.args, strict=True
        ):
            if produced != output:
                fields = tuple(
                    Field(f"i{n}") for n in range(len(ftypes[produced].shape_type))
                )
                bodies.append(Query(Table(output, fields), Table(produced, fields)))
                ftypes[output] = ftypes[produced]
        scheduled = Plan((*bodies, produces))

        # Only produced aliases are visible outside the plan; the others are
        # temporaries the scheduler introduced.
        self.tensor_ftypes.update((alias, ftypes[alias]) for alias in produces.args)
        self.plan_ftypes[id(scheduled)] = ftypes
        return scheduled

    def _eager_ftype(self, expression: LogicExpression, ndim: int) -> TensorFType:
        """The ftype of an eager-only result; eager Finch operations return
        dense ``BufferizedNDArray`` tensors."""
        element_type, fill = self._eager_type_and_fill(expression)
        return BufferizedNDArrayFType(
            buffer_type=NumpyBufferFType(element_type),
            ndim=ndim,
            dimension_type=TupleFType.from_tuple((ftype(np.intp),) * ndim),
            fill_value=fill,
        )

    def _eager_type_and_fill(self, expression: LogicExpression):
        match expression:
            case Literal(value):
                return ftype(value), StaticFill(value)
            case Table(Alias() as alias, _):
                tensor_ftype = self.tensor_ftypes[alias]
                return tensor_ftype.element_type, tensor_ftype.fill_value
            case MapJoin(Literal(op), args):
                types, fills = zip(
                    *(self._eager_type_and_fill(arg) for arg in args), strict=True
                )
                return op.element_type(types), infer_eager_fill(op, fills)
            case _:
                raise NotImplementedError(
                    f"Cannot infer the ftype of {type(expression).__name__}"
                )
