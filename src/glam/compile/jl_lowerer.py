"""Compile the Finch Logic plans of a Logic IR program to Finch Julia kernels."""

from __future__ import annotations

from finch.algebra.tensor import TensorFType
from finch.finch_logic import Alias, Produces

from ..backend.scheduler import COMPILE_JL, CompiledPlan, PlanFTypes, PlanKernels
from ..ir.logic_nodes import Function, Plan, plan_arguments
from ..passes.cfg_builder import logic_build_cfg


class JLLowerer:
    """Compile each plan of a Logic IR function to a Finch Julia kernel."""

    def compile_plan(
        self, plan: Plan, bindings: dict[Alias, TensorFType]
    ) -> CompiledPlan:
        """Compile ``plan`` for the ftypes of the aliases it binds."""
        arguments = {alias: bindings[alias] for alias in plan_arguments(plan)}
        defined = {
            alias: ftype for alias, ftype in bindings.items() if alias not in arguments
        }
        lib, _, shape_vars, _ = COMPILE_JL(plan, arguments | defined, {}, None)
        (produces,) = (body for body in plan.bodies if isinstance(body, Produces))
        return CompiledPlan(lib.main, arguments, produces.args, defined, shape_vars)

    def __call__(self, program: Function, plan_ftypes: PlanFTypes) -> PlanKernels:
        """Compile the plans to FinchJlKernels

        program: program whose plans to compile
        plan_ftypes: result of CrowsNestSchedulerPass, mapping the id of each
                     plan to the ftypes of its aliases

        Returns a CompiledPlan for each plan, keyed by id(plan).
        """
        kernels: PlanKernels = {}
        for block in logic_build_cfg(program).blocks.values():
            for statement in block.statements:
                if isinstance(statement, Plan):
                    kernels[id(statement)] = self.compile_plan(
                        statement, plan_ftypes[id(statement)]
                    )
        return kernels
