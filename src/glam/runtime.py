from .frontend.ir.parser import GlamParser
from .optimize.condition_extraction import ConditionExtraction
from .optimize.finch_logic_lowering import FinchLogicLowering


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str):
        parsed_program = GlamParser().parse_glam(program)
        condition_extracted = ConditionExtraction()(parsed_program)
        self.program = FinchLogicLowering()(condition_extracted)

    def __call__(self, *args):
        raise NotImplementedError
