"""Compile the Finch Logic plans of a Logic IR program to Finch Julia kernels."""

from __future__ import annotations

from dataclasses import dataclass

from finch.algebra.tensor import TensorFType
from finch.compile_jl.compiler import FinchJLKernel
from finch.finch_logic import Alias, Field, Produces

from ..backend.scheduler import COMPILE_JL, PlanFTypes
from ..ir.logic_nodes import Function, Plan
from ..passes.cfg_builder import logic_build_cfg


# The kernel each plan is compiled to, keyed by ``id(plan)``.
PlanKernels = dict[int, "CompiledPlan"]


@dataclass
class CompiledPlan:
    """A plan compiled to a Finch Julia kernel.

    The kernel takes one tensor for each alias in ``arguments``, in order, and
    returns the tensors of ``produced``. The kernel overwrites the aliases the
    plan defines before reading them, so those may be passed any storage of
    the right shape.
    """

    kernel: FinchJLKernel
    arguments: dict[Alias, TensorFType]
    produced: tuple[Alias, ...]
    shape_vars: dict[Alias, tuple[Field | None, ...]]


class JLLowerer:
    """Compile each plan of a Logic IR function to a Finch Julia kernel."""

    def compile_plan(
        self, plan: Plan, bindings: dict[Alias, TensorFType]
    ) -> CompiledPlan:
        """Compile ``plan`` for the ftypes of the aliases it binds."""
        lib, _, shape_vars, _ = COMPILE_JL(plan, bindings, {}, None)
        (produces,) = (body for body in plan.bodies if isinstance(body, Produces))
        return CompiledPlan(lib.main, bindings, produces.args, shape_vars)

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
