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
)

# The ftypes the scheduler gave the aliases of each plan, keyed by ``id(plan)``.
PlanFTypes = dict[int, dict[Alias, TensorFType]]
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


# Kernels compiled for plans and for eager operations share one runtime, so
# the Julia storage of their results can be passed between them.
JL_RUNTIME = DefaultFinchJLRuntime()

# TODO: Use the dense default formatter temporarily so reductions materialize
# dense outputs instead of SparseHash scratch tensors. Revert to FDFormatter
# after the sparse-output path avoids the extra materialization copy.
# The Julia scheduler used for the Finch Logic that eager operations compute.
COMPILE_GLAM = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicFormatter(LogicCompiler(FinchJLCompiler(JL_RUNTIME)))
                )
            )
        ),
        stats_factory=FDStatsFactory(),
        cache=True,
    )
)

# TODO: We currently use the dense default formatter temporarilyso that we get
# dense outputs instead of SparseHash scratch tensors. Revert to smart formatter
# eventually.
CROWS_NEST_SCHEDULER = DefaultLogicFactorizer(
    LogicSimplify(DefaultLoopOrderer(DefaultLogicFormatter(MockLogicLoader())))
)
CROWS_NEST_STATS = FDStatsFactory()

# Compiles the plans CROWS_NEST_SCHEDULER optimized. They are already
# scheduled, so they are lowered directly to Finch Julia.
COMPILE_JL = LogicCompiler(FinchJLCompiler(JL_RUNTIME))
