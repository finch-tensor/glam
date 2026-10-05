from .passes.logic_analyze.fill_analysis import FillAnalysisPass
from .compile.jl_lowerer import FinchJLKernelPass
from .passes.logic_optimize.crows_nest_scheduler import CrowsNestSchedulerPass
from .frontend.lark.parser import GlamParser
from .backend.scheduler import PlanKernels
from .interpreter import GlamInterpreter
from .ir import glam_nodes as glm
from .ir import logic_nodes as lgc
from .compile.logic_lowerer import LogicLowerer
from .passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from .passes.core_normalize.eager_expr_hoisting import EagerExprHoisting
from .passes.passes import Pass, PassContext, run_pipeline


CORE_STATIC_PIPELINE: tuple[Pass[glm.Function], ...] = (
    EagerExprHoisting(),
)

# Liveness analysis runs last, because the lowerer looks up its results by
# the statements of the program it lowers.
CORE_RUNTIME_PIPELINE: tuple[Pass[glm.Function], ...] = (
    LivenessAnalysisPass(),
)

# Fill analysis runs again after scheduling, because the scheduled plans
# replace the plans its results are keyed by.
LOGIC_RUNTIME_PIPELINE: tuple[Pass[lgc.Function], ...] = (
    FillAnalysisPass(),
    CrowsNestSchedulerPass(),
    FillAnalysisPass(),
    FinchJLKernelPass(),
)


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str):
        self.source_program = GlamParser().parse_glam(program)
        self.context = PassContext()
        self.core_program = run_pipeline(
            CORE_STATIC_PIPELINE, self.source_program, self.context
        )
        self.interpreter = GlamInterpreter()
        # Logic IR programs and their plan kernels, keyed by argument ftypes.
        # Both are determined by the ftypes alone.
        self.compiled_cache: dict[tuple, tuple[lgc.Function, PlanKernels]] = {}

    def _compile(self, args: tuple) -> tuple[lgc.Function, PlanKernels]:
        self.context.set_runtime_args(args)
        core_program = run_pipeline(CORE_RUNTIME_PIPELINE, self.core_program, self.context)
        program = LogicLowerer()(
            core_program, args, self.context.get_result(LivenessAnalysisPass)
        )
        program = run_pipeline(LOGIC_RUNTIME_PIPELINE, program, self.context)
        return program, self.context.get_result(FinchJLKernelPass)

    def __call__(self, *args):
        key = tuple(arg.ftype for arg in args)
        if key not in self.compiled_cache:
            self.compiled_cache[key] = self._compile(args)
        self.program, plan_kernels = self.compiled_cache[key]
        return self.interpreter(self.program, *args, plan_kernels=plan_kernels)
