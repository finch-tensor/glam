from .frontend.ir.parser import GlamParser
from .nodes import Function


class GlamExecutor:
    """Runtime entry point for a GLAM program."""

    def __init__(self, program: str):
        self.program: Function = GlamParser().parse_glam(program)

    def __call__(self, *args):
        raise NotImplementedError
