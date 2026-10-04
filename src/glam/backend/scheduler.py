"""Finch Logic scheduler used by the GLAM backend."""

from __future__ import annotations

from typing import Any

from finch.autoschedule.compiler import LogicCompiler
from finch.autoschedule.executor import LogicExecutor
from finch.autoschedule.factorizer.optimize import DefaultLogicFactorizer
from finch.autoschedule.formatter import DefaultLogicFormatter
from finch.autoschedule.loop_orderer import DefaultLoopOrderer
from finch.autoschedule.normalize import LogicNormalizer
from finch.autoschedule.tensor_stats.fd_stats import FDStatsFactory
from finch.compile_jl import DefaultFinchJLRuntime, FinchJLCompiler
from finch.compile_jl.compiler import FinchJLKernel
from finch.finch_logic import LogicSimplify


class _KernelCapturingLogicExecutor(LogicExecutor):
    """Remember the Finch Julia kernel loaded for the most recent plan."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.last_kernel: FinchJLKernel | None = None

    def _load_cached(self, *args: Any, **kwargs: Any):
        entry = super()._load_cached(*args, **kwargs)
        self.last_kernel = entry[0].main
        return entry


# TODO: Update finch-tensor to support returning the kernel
class _KernelCapturingRuntime(DefaultFinchJLRuntime):
    """Remember the complete argument tuple used for a compiled kernel call."""

    def __init__(self) -> None:
        super().__init__()
        self.last_arguments: tuple[Any, ...] | None = None

    def kernel_call(self, func_name, kernel, args):
        self.last_arguments = tuple(args)
        return super().kernel_call(func_name, kernel, args)


class GlamScheduler(LogicNormalizer):
    """GLAM's Finch Logic scheduler, with access to its compiled Julia kernel."""

    def __init__(self):
        self.runtime = _KernelCapturingRuntime()
        self.executor = _KernelCapturingLogicExecutor(
            DefaultLogicFactorizer(
                LogicSimplify(
                    DefaultLoopOrderer(
                        DefaultLogicFormatter(
                            LogicCompiler(FinchJLCompiler(self.runtime))
                        )
                    )
                )
            ),
            stats_factory=FDStatsFactory(),
            cache=True,
        )
        super().__init__(self.executor)

    def run_with_kernel(self, plan, bindings):
        """Schedule ``plan`` and return its results, kernel, and arguments."""
        self.executor.last_kernel = None
        self.runtime.last_arguments = None
        public_argument_count = len(bindings)
        results = self(plan, bindings)
        if self.executor.last_kernel is None or self.runtime.last_arguments is None:
            raise RuntimeError("GLAM scheduler did not load a FinchJLKernel")
        return (
            results,
            self.executor.last_kernel,
            self.runtime.last_arguments,
            public_argument_count,
        )


# TODO: Use the dense default formatter temporarily so reductions materialize
# dense outputs instead of SparseHash scratch tensors. Revert to FDFormatter
# after the sparse-output path avoids the extra materialization copy.
# The Julia scheduler used to compile opaque Finch Logic plans in GLAM programs.
COMPILE_GLAM = GlamScheduler()
