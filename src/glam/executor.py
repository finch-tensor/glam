from dataclasses import dataclass

from .passes.logic_analyze.fill_analysis import FillAnalysisPass
from .compile.jl_lowerer import JLLowerer
from .compile.kernels import CompiledProgram, EagerPlan
from .passes.logic_optimize.crows_nest_scheduler import CrowsNestSchedulerPass
from .passes.logic_optimize.inline_single_read_intermediates import (
    InlineSingleReadIntermediatesPass,
)
from .passes.logic_optimize.query_into_conversion import QueryIntoConversionPass
from .frontend.lark.parser import GlamParser
from .interpreter import GlamInterpreter
from .ir import glam_nodes as glm
from .ir import logic_nodes as lgc
from .compile.logic_lowerer import LogicLowerer
from .passes.core_analyze.fill_analysis import StaticFillAnalysisPass
from .passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from .passes.core_analyze.loop_analysis import LoopAnalysisPass
from .passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from .passes.core_analyze.shape_analysis import ShapeAnalysisPass
from .passes.core_normalize.eager_expr_hoisting import EagerExprHoisting
from .passes.core_optimize.active_set import ActiveSetPass
from .passes.passes import Pass, PassContext, run_pipeline


CORE_STATIC_PIPELINE: tuple[Pass[glm.Function], ...] = (
    EagerExprHoisting(),
)

# Liveness runs after every rewrite, because its results are looked up by the
# statements of the program being lowered.
CORE_RUNTIME_PIPELINE: tuple[Pass[glm.Function], ...] = (
    LivenessAnalysisPass(),
)

# The active set rewrite needs the loop dependent arguments, shapes, and fills
# of the program it rewrites.
CORE_RUNTIME_WITH_OPT_PIPELINE: tuple[Pass[glm.Function], ...] = (
    LoopAnalysisPass(),
    LoopDependenceAnalysisPass(),
    ShapeAnalysisPass(),
    StaticFillAnalysisPass(),
    ActiveSetPass(),
    *CORE_RUNTIME_PIPELINE,
)

LOGIC_RUNTIME_PIPELINE: tuple[Pass[lgc.Function], ...] = (
    InlineSingleReadIntermediatesPass(),
    QueryIntoConversionPass(),
    FillAnalysisPass(),
    CrowsNestSchedulerPass(),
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
        """optimize selects CORE_RUNTIME_WITH_OPT_PIPELINE over CORE_RUNTIME_PIPELINE."""
        self.core_runtime_pipeline = (
            CORE_RUNTIME_WITH_OPT_PIPELINE if optimize else CORE_RUNTIME_PIPELINE
        )
        self.source_program = GlamParser().parse_glam(program)
        self.context = PassContext()
        self.core_program = run_pipeline(
            CORE_STATIC_PIPELINE, self.source_program, self.context
        )
        self.interpreter = GlamInterpreter()

        self.compiled_cache: dict[RuntimeCacheKey, CompiledProgram] = {}

    def _compile(self, args: tuple) -> CompiledProgram:
        self.context.set_runtime_args(args)
        core_program = run_pipeline(
            self.core_runtime_pipeline, self.core_program, self.context
        )
        program = LogicLowerer()(
            core_program, args, self.context.get_result(LivenessAnalysisPass)
        )
        program = run_pipeline(LOGIC_RUNTIME_PIPELINE, program, self.context)
        plan_kernels = JLLowerer()(
            program, self.context.get_result(CrowsNestSchedulerPass)
        )
        eager_fills = self.context.get_result(FillAnalysisPass).eager_fills
        eager_kernels = {
            eager_id: EagerPlan(fill) for eager_id, fill in eager_fills.items()
        }
        return CompiledProgram(program, plan_kernels, eager_kernels)

    def __call__(self, *args):
        key = RuntimeCacheKey.from_args(args)
        if key not in self.compiled_cache:
            compiled = self._compile(args)
            # Validate that the interpreter can run the compiled code
            self.interpreter.validate_inputs(
                compiled.program, *args, plan_kernels=compiled.plan_kernels
            )
            self.compiled_cache[key] = compiled
        compiled = self.compiled_cache[key]
        self.program = compiled.program
        return self.interpreter(compiled, *args)
