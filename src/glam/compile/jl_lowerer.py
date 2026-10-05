"""Compile the Finch Logic plans of a Logic IR program to Finch Julia kernels."""

from __future__ import annotations

from ..backend.scheduler import COMPILE_GLAM_PLAN, PlanFTypes, PlanKernels
from ..ir.logic_nodes import Function, Plan, plan_arguments
from ..passes.cfg_builder import logic_build_cfg
from ..passes.logic_analyze.fill_analysis import FillAnalysisPass
from ..passes.logic_optimize.crows_nest_scheduler import CrowsNestSchedulerPass
from ..passes.passes import Pass, PassContext


class FinchJLKernelPass(Pass[Function]):
    """Pass that compiles each plan to a Finch Julia kernel.

    Plans are compiled with the ftypes ``CrowsNestSchedulerPass`` gave them,
    and with the argument fills ``FillAnalysisPass`` expects, which the
    interpreter gives the arguments before running a plan. The result is a
    ``CompiledPlan`` for each plan, keyed by ``id(plan)``.
    """

    def run(self, program: Function, context: PassContext) -> Function:
        plan_ftypes: PlanFTypes = context.get_result(CrowsNestSchedulerPass)
        logic_plan_arg_fill_dict = context.get_result(FillAnalysisPass)
        kernels: PlanKernels = {}
        for block in logic_build_cfg(program).blocks.values():
            for statement in block.statements:
                if not isinstance(statement, Plan):
                    continue
                ftypes = plan_ftypes[id(statement)]
                fills = logic_plan_arg_fill_dict.get(id(statement), {})
                arguments = {
                    alias: ftypes[alias].with_fill(fills[alias])
                    if alias in fills
                    else ftypes[alias]
                    for alias in plan_arguments(statement)
                }
                defined = {
                    alias: ftype
                    for alias, ftype in ftypes.items()
                    if alias not in arguments
                }
                kernels[id(statement)] = COMPILE_GLAM_PLAN(
                    statement, arguments, defined
                )
        context.set_result(self, kernels)
        return program
