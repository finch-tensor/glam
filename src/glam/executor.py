from .analyze.logic.fill_analysis import FillAnalysisPass
from .frontend.lark.parser import GlamParser
from .interpreter import GlamInterpreter, PlanArgumentFills
from .ir import glam_nodes as glm
from .ir import logic_nodes as lgc
from .ir.logic_lowerer import FinchLogicLowerer
from .normalize.core.eager_arg_hoisting import EagerArgHoisting
from .normalize.core.eager_op_hoisting import EagerOpHoisting
from .passes import Pass, PassContext, run_pipeline

# Runs once per program, when the executor is created.
CORE_STATIC_PIPELINE: tuple[Pass[glm.Function], ...] = (
    EagerOpHoisting(),
    EagerArgHoisting(),
)

# Run on each call whose argument types have not been seen before; the Glam IR
# is lowered to the Logic IR between the two.
CORE_RUNTIME_PIPELINE: tuple[Pass[glm.Function], ...] = ()
LOGIC_RUNTIME_PIPELINE: tuple[Pass[lgc.Function], ...] = (FillAnalysisPass(),)


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str):
        self.source_program = GlamParser().parse_glam(program)
        self.context = PassContext()
        self.core_program = run_pipeline(
            CORE_STATIC_PIPELINE, self.source_program, self.context
        )
        self.interpreter = GlamInterpreter()
        # Logic IR programs and their plan argument fills, keyed by argument
        # ftypes. Both are determined by the ftypes alone, and reusing the same
        # plan objects lets the interpreter reuse its compiled kernels.
        self.compiled_cache: dict[tuple, tuple[lgc.Function, PlanArgumentFills]] = {}

    def _compile(self, args: tuple) -> tuple[lgc.Function, PlanArgumentFills]:
        self.context.set_runtime_args(args)
        core_program = run_pipeline(CORE_RUNTIME_PIPELINE, self.core_program, self.context)
        program = FinchLogicLowerer()(core_program, args)
        program = run_pipeline(LOGIC_RUNTIME_PIPELINE, program, self.context)
        return program, self.context.get_result(FillAnalysisPass)

    def __call__(self, *args):
        key = tuple(arg.ftype for arg in args)
        if key not in self.compiled_cache:
            self.compiled_cache[key] = self._compile(args)
        self.program, plan_argument_fills = self.compiled_cache[key]
        return self.interpreter(
            self.program, *args, plan_argument_fills=plan_argument_fills
        )
