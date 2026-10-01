"""Finch Logic scheduler used by the GLAM backend."""

from finch.autoschedule.compiler import LogicCompiler
from finch.autoschedule.executor import LogicExecutor
from finch.autoschedule.factorizer.optimize import DefaultLogicFactorizer
from finch.autoschedule.formatter import DefaultLogicFormatter
from finch.autoschedule.loop_orderer import DefaultLoopOrderer
from finch.autoschedule.normalize import LogicNormalizer
from finch.autoschedule.tensor_stats.fd_stats import FDStatsFactory
from finch.compile_jl import DefaultFinchJLRuntime, FinchJLCompiler
from finch.finch_logic import LogicSimplify


# TODO: Use the dense default formatter temporarily so reductions materialize
# dense outputs instead of SparseHash scratch tensors. Revert to FDFormatter
# after the sparse-output path avoids the extra materialization copy.
# The Julia scheduler used to compile opaque Finch Logic plans in GLAM programs.
COMPILE_GLAM = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicFormatter(
                        LogicCompiler(FinchJLCompiler(DefaultFinchJLRuntime()))
                    )
                )
            )
        ),
        stats_factory=FDStatsFactory(),
        cache=True,
    )
)
