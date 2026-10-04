from .frontend.lark.parser import GlamParser
from .interpreter import GlamInterpreter
from .backend.logic_lowerer import FinchLogicLowerer
from .normalize.eager_arg_hoisting import EagerArgHoisting
from .normalize.eager_op_hoisting import EagerOpHoisting
# from .normalize.op_resolution_deprecated import OpResolution


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str):
        self.source_program = GlamParser().parse_glam(program)
        self.eager_ops_hoisted = EagerOpHoisting()(self.source_program)
        self.eager_args_hoisted = EagerArgHoisting()(self.eager_ops_hoisted)
        self.program = self.eager_args_hoisted
        self.interpreter = GlamInterpreter()

    def __call__(self, *args):
        self.program = FinchLogicLowerer()(self.eager_args_hoisted, args)
        return self.interpreter(self.program, *args)
