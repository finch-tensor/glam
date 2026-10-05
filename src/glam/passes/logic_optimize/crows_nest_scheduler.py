"""Optimize the Finch Logic plans of a Logic IR program with the scheduler."""

from __future__ import annotations

import warnings
from typing import cast

import numpy as np
from finch.algebra import (
    AbstractFill,
    DynamicFill,
    StaticFill,
    TensorFType,
    TupleFType,
    ftype,
)
from finch.codegen import NumpyBufferFType
from finch.tensor import BufferizedNDArrayFType

from ...backend.scheduler import CROWS_NEST_SCHEDULER, CROWS_NEST_STATS, PlanFTypes
from ...ir.glam_op import infer_eager_fill
from ...ir.logic_nodes import (
    Alias,
    EagerQuery,
    Field,
    ForLoop,
    Function,
    IfElse,
    Literal,
    LogicNode,
    Plan,
    Query,
    Table,
    While,
    plan_arguments,
)
from ..logic_analyze.fill_analysis import FillAnalysisPass
from ..passes import Pass, PassContext


class CrowsNestScheduler:
    def __init__(
        self,
        tensor_ftypes: dict[Alias, TensorFType],
        logic_plan_arg_fill_dict: dict[int, dict[Alias, AbstractFill]],
    ):
        # The ftype of each alias defined so far. Statements are visited in
        # program order, so an alias is defined before the plans that read it.
        self.tensor_ftypes = tensor_ftypes
        self.logic_plan_arg_fill_dict = logic_plan_arg_fill_dict
        self.plan_ftypes: PlanFTypes = {}

    def rewrite(self, node: LogicNode) -> LogicNode:
        match node:
            case Plan():
                return self._schedule_plan(node)
            case EagerQuery(Table(Alias() as alias, idxs), Literal(op), args):
                self.tensor_ftypes[alias] = self._eager_ftype(op, args, len(idxs))
                return node
            case Function(name, args, bodies):
                return Function(name, args, tuple(map(self.rewrite, bodies)))
            case While(cond, bodies):
                return While(cond, tuple(map(self.rewrite, bodies)))
            case ForLoop(index, iterable, bodies):
                return ForLoop(index, iterable, tuple(map(self.rewrite, bodies)))
            case IfElse(cond, if_bodies, else_bodies):
                return IfElse(
                    cond,
                    tuple(map(self.rewrite, if_bodies)),
                    tuple(map(self.rewrite, else_bodies)),
                )
            case _:
                return node

    def _schedule_plan(self, plan: Plan) -> Plan:
        arguments = {alias: self.tensor_ftypes[alias] for alias in plan_arguments(plan)}
        for alias, fill in self.logic_plan_arg_fill_dict.get(id(plan), {}).items():
            known_fill = arguments[alias].fill_value
            if isinstance(known_fill, (StaticFill, DynamicFill)) and known_fill != fill:
                warnings.warn(
                    f"{alias.name} has fill {known_fill!r}, but fill analysis "
                    f"expects {fill!r}; scheduling with the expected fill",
                    stacklevel=2,
                )
            arguments[alias] = arguments[alias].with_fill(fill)
            
        # The Crows nest scheduler affects inputs and outputs as follows
        # 1. can reduce the number of input arguments from dead code elimination
        # 2. keeps number of output arguments the same but the arguments
        #    themselves can change due to copy propagation.
        _, ftypes, _, optimized = CROWS_NEST_SCHEDULER(
            plan, arguments, {}, CROWS_NEST_STATS
        )

        # TODO: This is a temporary hack
        # Due to copy propagation the expected output alias might not
        # be the one produced by the optimized program. So we insert
        # explicit copies so that we get our expected alias.
        *_, produces = plan.bodies
        *bodies, optimized_produces = optimized.bodies
        for output, produced in zip(
            produces.args, optimized_produces.args, strict=True
        ):
            if produced != output:
                fields = tuple(Field(f"i{n}") for n in range(ftypes[produced].ndim))
                bodies.append(Query(Table(output, fields), Table(produced, fields)))
                ftypes[output] = ftypes[produced]
        scheduled = Plan((*bodies, produces))

        # TODO: we really should be doing dataflow analysis for ftypes, what we are
        # doing with our current approach assumes that ftypes from multiple branches for
        # the same alias are the same which may not be true.
        self.tensor_ftypes.update((alias, ftypes[alias]) for alias in produces.args)
        self.plan_ftypes[id(scheduled)] = ftypes
        return scheduled

    def _eager_ftype(
        self, op, args: tuple[Literal | Table, ...], ndim: int
    ) -> TensorFType:
        """The ftype of an eager-only result; eager Finch operations return
        dense ``BufferizedNDArray`` tensors."""
        types, fills = [], []
        for arg in args:
            match arg:
                case Literal(value):
                    types.append(ftype(value))
                    fills.append(StaticFill(value))
                case Table(Alias() as alias, _):
                    types.append(self.tensor_ftypes[alias].element_type)
                    fills.append(self.tensor_ftypes[alias].fill_value)
        return BufferizedNDArrayFType(
            buffer_type=NumpyBufferFType(op.element_type(tuple(types))),
            ndim=ndim,
            dimension_type=TupleFType.from_tuple((ftype(np.intp),) * ndim),
            fill_value=infer_eager_fill(op, tuple(fills)),
        )


class CrowsNestSchedulerPass(Pass[Function]):
    """Calls Crows Nest Scheduler on logic plan."""

    def run(self, program: Function, context: PassContext) -> Function:
        if context.args is None:
            raise ValueError("CrowsNestSchedulerPass needs runtime arguments")
        scheduler = CrowsNestScheduler(
            dict(zip(program.args, (arg.ftype for arg in context.args), strict=True)),
            context.get_result(FillAnalysisPass),
        )
        scheduled = cast(Function, scheduler.rewrite(program))
        context.set_result(self, scheduler.plan_ftypes)
        return scheduled
