"""Finch Logic scheduler used by the GLAM backend."""

from finch.autoschedule.compiler import LogicCompiler
from finch.autoschedule.executor import LogicExecutor
from finch.autoschedule.factorizer.optimize import DefaultLogicFactorizer
from finch.autoschedule.formatter import FDFormatter
from finch.autoschedule.loop_orderer import DefaultLoopOrderer
from finch.autoschedule.normalize import LogicNormalizer
from finch.autoschedule.tensor_stats.fd_stats import FDStatsFactory
from finch.compile_jl import DefaultFinchJLRuntime, FinchJLCompiler
from finch.finch_logic import LogicSimplify


# The Julia scheduler used to compile opaque Finch Logic plans in GLAM programs.
COMPILE_GLAM = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    FDFormatter(LogicCompiler(FinchJLCompiler(DefaultFinchJLRuntime())))
                )
            )
        ),
        stats_factory=FDStatsFactory(),
        cache=True,
    )
)
