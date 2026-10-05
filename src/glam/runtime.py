from .analyze.core.cfg_builder import glam_build_cfg
from .analyze.logic.cfg_builder import logic_build_cfg
from .analyze.logic.fill_analysis import FillAnalysis
from .frontend.lark.parser import GlamParser
from .interpreter import GlamInterpreter, PlanArgumentFills
from .ir import logic_nodes as lgc
from .ir.logic_lowerer import FinchLogicLowerer
from .normalize.core.eager_arg_hoisting import EagerArgHoisting
from .normalize.core.eager_op_hoisting import EagerOpHoisting
# from .normalize.core.op_resolution_deprecated import OpResolution


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str):
        self.source_program = GlamParser().parse_glam(program)
        self.eager_ops_hoisted = EagerOpHoisting()(self.source_program)
        self.eager_args_hoisted = EagerArgHoisting()(self.eager_ops_hoisted)
        self.cfg = glam_build_cfg(self.eager_args_hoisted)
        self.interpreter = GlamInterpreter()
        # Logic IR program and plan argument fills, keyed by argument ftypes.
        # Both are determined by the ftypes alone, and reusing the same plan
        # objects lets the interpreter reuse its compiled kernels.
        self.lowered_cache: dict[tuple, tuple[lgc.Function, PlanArgumentFills]] = {}

    def __call__(self, *args):
        key = tuple(arg.ftype for arg in args)
        cached = self.lowered_cache.get(key)
        if cached is not None:
            self.program, self.plan_argument_fills = cached
            return self.interpreter(
                self.program, *args, plan_argument_fills=self.plan_argument_fills
            )

        self.program = FinchLogicLowerer()(self.eager_args_hoisted, self.cfg, args)
        fills = FillAnalysis(
            logic_build_cfg(self.program),
            dict(zip(self.program.args, args, strict=True)),
        )
        fills.analyze()
        # Fills expected for each plan's arguments, keyed by id(plan).
        self.plan_argument_fills = fills.plan_argument_fills()
        self.lowered_cache[key] = (self.program, self.plan_argument_fills)
        return self.interpreter(
            self.program, *args, plan_argument_fills=self.plan_argument_fills
        )
