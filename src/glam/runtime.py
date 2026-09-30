from .frontend.ir.parser import GlamParser
from .interpreter import GlamInterpreter
from .optimize.condition_extraction import ConditionExtraction
from .optimize.logic_lowering import FinchLogicLowering


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str):
        self.source_program = GlamParser().parse_glam(program)
        self.condition_extracted = ConditionExtraction()(self.source_program)
        self.program = self.condition_extracted

    def __call__(self, *args):
        self.program = FinchLogicLowering()(self.condition_extracted, args)
        return GlamInterpreter(self.program, *args)()
