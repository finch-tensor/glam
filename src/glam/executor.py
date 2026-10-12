from dataclasses import dataclass, replace

from finch import finch_notation as ntn

from .compile.assembly_lowerer import AssemblyLowerer
from .compile.notation_lowerer import NotationKernel, NotationLowerer
from .frontend.lark.parser import GlamParser
from .interpreter import GlamInterpreter
from .ir import assembly_nodes as asm
from .ir import core_nodes as glm
from .passes.core_analyze.reduction_init_analysis import ReductionInitAnalysis
from .passes.core_analyze.fill_analysis import FillAnalysisPass
from .passes.core_analyze.ftype_analysis import FTypeAnalysisPass
from .passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from .passes.core_analyze.loop_analysis import LoopAnalysisPass
from .passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from .passes.core_normalize.eager_expr_hoisting import EagerExprHoisting
from .passes.core_normalize.infer_inplace_ops import InferInplaceOps
from .passes.core_normalize.remove_read_write_overlap import (
    RemoveReadWriteOverlapPass,
)
from .passes.core_optimize.active_set import ActiveSetPass
from .passes.core_optimize.copy_propagation import CopyPropagation
from .passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from .passes.core_optimize.loop_ordering import LoopOrderingPass
from .passes.notation_analyze.reaching_definitions import ReachingDefinitionsPass
from .passes.notation_optimize.loop_invariant_code_motion import (
    LoopInvariantCodeMotionPass,
)
from .passes.passes import (
    GlamPassContext,
    NotationPassContext,
    Pass,
    run_pipeline,
)


NORMALIZATION_PIPELINE: tuple[Pass[glm.Function], ...] = (
    EagerExprHoisting(),
    InferInplaceOps(),
    RemoveReadWriteOverlapPass(),
)


CORE_STATIC_PIPELINE: tuple[Pass[glm.Function], ...] = (
    *NORMALIZATION_PIPELINE,
    CopyPropagation(),
    DeadCodeEliminationPass(),
    LoopOrderingPass(),
    LivenessAnalysisPass(),
)


CORE_STATIC_WITH_OPT_PIPELINE: tuple[Pass[glm.Function], ...] = (
    *NORMALIZATION_PIPELINE,
    LoopAnalysisPass(),
    LoopDependenceAnalysisPass(),
    ActiveSetPass(),
    CopyPropagation(),
    DeadCodeEliminationPass(),
    LoopOrderingPass(),
    LivenessAnalysisPass(),
)

# Fills depend on the element types of the runtime arguments.
CORE_RUNTIME_PIPELINE: tuple[Pass[glm.Function], ...] = (
    ReductionInitAnalysis(),
    FillAnalysisPass(),
    FTypeAnalysisPass(),
)

# Run on the Finch Notation function of each kernel block independently.
NOTATION_PIPELINE: tuple[Pass[ntn.Function], ...] = (
    ReachingDefinitionsPass(),
    LoopInvariantCodeMotionPass(),
)


@dataclass(eq=True, frozen=True)
class RuntimeCacheKey:
    """Key for compiled programs, determined by the runtime arguments."""

    arg_ftypes: tuple

    @classmethod
    def from_args(cls, args: tuple) -> "RuntimeCacheKey":
        return cls(arg_ftypes=tuple(arg.ftype for arg in args))


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str, optimize: bool = False):
        """optimize selects CORE_STATIC_WITH_OPT_PIPELINE over CORE_STATIC_PIPELINE."""
        core_static_pipeline = (
            CORE_STATIC_WITH_OPT_PIPELINE if optimize else CORE_STATIC_PIPELINE
        )
        self.source_program = GlamParser().parse_glam(program)
        self.context = GlamPassContext(self.source_program)
        self.core_program = run_pipeline(
            core_static_pipeline, self.source_program, self.context
        )
        self.interpreter = GlamInterpreter()

        self.compiled_cache: dict[RuntimeCacheKey, asm.Function] = {}

    def _compile(self, args: tuple) -> asm.Function:
        self.context.set_runtime_args(args)
        program = run_pipeline(CORE_RUNTIME_PIPELINE, self.core_program, self.context)
        fills = self.context.get_result(FillAnalysisPass)
        kernels = NotationLowerer()(
            program,
            self.context.get_result(LivenessAnalysisPass),
            self.context.get_result(FTypeAnalysisPass),
            self.context.get_result(ReductionInitAnalysis),
        )
        kernels = {
            block_id: self._run_notation_pipeline(kernel)
            for block_id, kernel in kernels.items()
        }
        return AssemblyLowerer()(program, kernels, fills.eager_fills)

    def _run_notation_pipeline(self, kernel: NotationKernel) -> NotationKernel:
        # Each kernel gets its own context, so no pass sees the results of
        # another kernel.
        context = NotationPassContext()
        function = run_pipeline(NOTATION_PIPELINE, kernel.function, context)
        return replace(kernel, function=function)

    def __call__(self, *args):
        key = RuntimeCacheKey.from_args(args)
        if key not in self.compiled_cache:
            compiled = self._compile(args)
            # Validate that the interpreter can run the compiled code
            self.interpreter.validate_inputs(compiled, *args)
            self.compiled_cache[key] = compiled
        return self.interpreter(self.compiled_cache[key], *args)
