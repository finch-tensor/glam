"""Finch Logic scheduling and compilation used by the GLAM backend."""

from __future__ import annotations

from finch.algebra.tensor import TensorFType
from finch.autoschedule.compiler import CompilerFormLowerer, LogicCompiler
from finch.autoschedule.executor import LogicExecutor
from finch.autoschedule.factorizer.optimize import DefaultLogicFactorizer
from finch.autoschedule.formatter import DefaultLogicFormatter
from finch.autoschedule.loop_orderer import DefaultLoopOrderer
from finch.autoschedule.normalize import LogicNormalizer
from finch.autoschedule.tensor_stats.fd_stats import FDStatsFactory
from finch.compile_jl import DefaultFinchJLRuntime, FinchJLCompiler
from finch.finch_logic import (
    Alias,
    LogicSimplify,
    MockLogicLoader,
)

# The ftypes the scheduler gave the aliases of each plan, keyed by ``id(plan)``.
PlanFTypes = dict[int, dict[Alias, TensorFType]]

JL_RUNTIME = DefaultFinchJLRuntime()

CROWS_NEST_STATS = FDStatsFactory()

# TODO: We currently use the dense default formatter temporarilyso that we get
# dense outputs instead of SparseHash scratch tensors. Revert to smart formatter
# eventually.
COMPILE_EAGER = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicFormatter(
                        CompilerFormLowerer(LogicCompiler(FinchJLCompiler(JL_RUNTIME)))
                    )
                )
            )
        ),
        stats_factory=CROWS_NEST_STATS,
        cache=True,
    )
)

# TODO: We currently use the dense default formatter temporarilyso that we get
# dense outputs instead of SparseHash scratch tensors. Revert to smart formatter
# eventually.
CROWS_NEST_SCHEDULER = DefaultLogicFactorizer(
    LogicSimplify(DefaultLoopOrderer(DefaultLogicFormatter(MockLogicLoader())))
)

# Compiles the plans CROWS_NEST_SCHEDULER optimized. They are already
# scheduled, so they are lowered directly to Finch Julia.
COMPILE_JL = CompilerFormLowerer(LogicCompiler(FinchJLCompiler(JL_RUNTIME)))
