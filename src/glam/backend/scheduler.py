"""Finch Logic scheduling and compilation used by the GLAM backend."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from finch.algebra import Tensor, is_dynamic
from finch.algebra.tensor import TensorFType
from finch.autoschedule.compiler import LogicCompiler
from finch.autoschedule.executor import LogicExecutor
from finch.autoschedule.factorizer.optimize import DefaultLogicFactorizer
from finch.autoschedule.formatter import DefaultLogicFormatter
from finch.autoschedule.loop_orderer import DefaultLoopOrderer
from finch.autoschedule.normalize import LogicNormalizer
from finch.autoschedule.tensor_stats.fd_stats import FDStatsFactory
from finch.compile_jl import DefaultFinchJLRuntime, FinchJLCompiler
from finch.compile_jl.compiler import FinchJLKernel
from finch.finch_logic import (
    Alias,
    Field,
    LogicSimplify,
    MockLogicLoader,
    Plan,
    Produces,
)

# The ftypes the scheduler gave the aliases of each plan, keyed by ``id(plan)``.
PlanFTypes = dict[int, dict[Alias, TensorFType]]
# The kernel each plan is compiled to, keyed by ``id(plan)``.
PlanKernels = dict[int, "CompiledPlan"]


class GlamPlanScheduler:
    """Run the Finch Logic scheduling stages on a plan without executing it.

    These are the stages of ``COMPILE_GLAM``, but the plan is not passed
    through a ``LogicExecutor`` and the final stage is a ``MockLogicLoader``
    rather than the Finch Julia compiler, so scheduling needs only the ftypes
    of the plan's arguments and returns the optimized plan.
    """

    def __init__(self):
        self.loader = DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(DefaultLogicFormatter(MockLogicLoader()))
            )
        )
        self.stats_factory = FDStatsFactory()

    def __call__(
        self, plan: Plan, bindings: dict[Alias, TensorFType]
    ) -> tuple[Plan, dict[Alias, TensorFType]]:
        """Return the optimized ``plan`` and the ftypes of every alias in it."""
        # The default factorizer, loop orderer, and formatter do not consult
        # tensor statistics, so no statistics are needed for the arguments.
        _, ftypes, _, optimized = self.loader(
            plan, dict(bindings), {}, self.stats_factory
        )
        return optimized, ftypes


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


class GlamPlanCompiler:
    """Compile a plan optimized by ``GlamPlanScheduler`` to a Finch Julia kernel.

    The plan is already scheduled, so it is lowered directly to Finch Julia
    without being scheduled again.
    """

    def __init__(self, runtime: DefaultFinchJLRuntime):
        self.compiler = LogicCompiler(FinchJLCompiler(runtime))
        self.stats_factory = FDStatsFactory()

    def __call__(
        self,
        plan: Plan,
        arguments: dict[Alias, TensorFType],
        defined: dict[Alias, TensorFType],
    ) -> CompiledPlan:
        """Compile ``plan`` for the ftypes of the aliases it reads before
        defining them, and the scheduled ftypes of the aliases it defines."""
        # The scheduled fills of the defined aliases are those known when
        # lowering. Infer them from the argument fills instead.
        fills = plan.infer_fill_value(
            {alias: ftype.fill_value for alias, ftype in arguments.items()}
        )
        defined = {
            alias: ftype.with_fill(fills[alias]) for alias, ftype in defined.items()
        }
        lib, _, shape_vars, _ = self.compiler(
            plan, arguments | defined, {}, self.stats_factory
        )
        (produces,) = (body for body in plan.bodies if isinstance(body, Produces))
        return CompiledPlan(
            lib.main, arguments, produces.args, defined, shape_vars
        )


# Kernels compiled for plans and for eager operations share one runtime, so
# the Julia storage of their results can be passed between them.
_RUNTIME = DefaultFinchJLRuntime()

# TODO: Use the dense default formatter temporarily so reductions materialize
# dense outputs instead of SparseHash scratch tensors. Revert to FDFormatter
# after the sparse-output path avoids the extra materialization copy.
# The Julia scheduler used for the Finch Logic that eager operations compute.
COMPILE_GLAM = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicFormatter(LogicCompiler(FinchJLCompiler(_RUNTIME)))
                )
            )
        ),
        stats_factory=FDStatsFactory(),
        cache=True,
    )
)
# The scheduling stages of COMPILE_GLAM, used to optimize plans when lowering.
SCHEDULE_GLAM = GlamPlanScheduler()
# Compiles the plans SCHEDULE_GLAM optimized.
COMPILE_GLAM_PLAN = GlamPlanCompiler(_RUNTIME)
