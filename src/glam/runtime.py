from .frontend.ir.parser import GlamParser
from .interpreter import GlamInterpreter
from .backend.logic_lowerer import FinchLogicLowerer
from .normalize.condition_extraction import ConditionExtraction
from .normalize.eager_op_hoisting import EagerOpHoisting


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str):
        self.source_program = GlamParser().parse_glam(program)
        self.eager_ops_hoisted = EagerOpHoisting()(self.source_program)
        self.condition_extracted = ConditionExtraction()(self.eager_ops_hoisted)
        self.program = self.condition_extracted

    def __call__(self, *args):
        self.program = FinchLogicLowerer()(self.condition_extracted, args)
        return GlamInterpreter(self.program, *args)()
