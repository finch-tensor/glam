"""Compile the Finch Logic plans of a Logic IR program to Finch Julia kernels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from finch.algebra import Tensor, is_dynamic
from finch.algebra.tensor import TensorFType
from finch.compile_jl.compiler import FinchJLKernel
from finch.finch_logic import Alias, Field, Produces

from ..backend.scheduler import COMPILE_JL, PlanFTypes
from ..ir.logic_nodes import Function, Plan, plan_arguments
from ..passes.cfg_builder import logic_build_cfg


# The kernel each plan is compiled to, keyed by ``id(plan)``.
PlanKernels = dict[int, "CompiledPlan"]


@dataclass
class CompiledPlan:
    """A plan compiled to a Finch Julia kernel.

    The kernel takes tensors of the ftypes of ``arguments``, the aliases the
    plan reads before defining them, then one tensor for each
    alias in ``defined``, and returns the tensors of ``produced``. It
    overwrites the defined tensors before reading them, so once it has been
    called with ``destinations``, later calls may pass ``None`` in their place.
    """

    kernel: FinchJLKernel
    arguments: dict[Alias, TensorFType]
    produced: tuple[Alias, ...]
    defined: dict[Alias, TensorFType]
    shape_vars: dict[Alias, tuple[Field | None, ...]]

    def destinations(self, arguments: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        """Allocate tensors for the defined aliases, shaped by ``arguments``."""
        shapes = dict[Field | None, np.intp]()
        for alias, tensor in zip(self.arguments, arguments, strict=True):
            for idx, dim in zip(self.shape_vars[alias], tensor.shape, strict=True):
                if idx is not None:
                    shapes[idx] = dim
        destinations = []
        for alias, ftype in self.defined.items():
            shape = tuple(shapes.get(idx, 1) for idx in self.shape_vars[alias])
            if is_dynamic(ftype.fill_value):
                destinations.append(ftype.construct(shape, fill_value=ftype.fill_value))
            else:
                destinations.append(ftype.construct(shape))
        return tuple(destinations)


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
