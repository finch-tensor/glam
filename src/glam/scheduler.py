from finch.autoschedule.compiler import LogicCompiler
from finch.autoschedule.executor import LogicExecutor
from finch.autoschedule.factorizer.optimize import DefaultLogicFactorizer
from finch.autoschedule.formatter import DefaultLogicFormatter
from finch.autoschedule.loop_orderer import DefaultLoopOrderer
from finch.autoschedule.normalize import LogicNormalizer
from finch.compile_jl.compiler import FinchJLCompiler
from finch.compile_jl.runtime import DefaultFinchJLRuntime
from finch.finch_logic import LogicSimplify


COMPILE_JULIA = LogicNormalizer(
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
        cache=True,
    )
)
