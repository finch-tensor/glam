from .parser import parse_glam
from .nodes import Alias
from .optimize import optimize
from .backend.lower import GlamLower
from .backend.interpreter import GlamInterpreter
from .symbolic.environment import Namespace

from finch import FinchJLTensor
import finchlite.finch_logic.nodes as fl_node
import finchlite.finch_logic.stages as fl


class GlamCompiler:
    def __init__(self, scheduler: fl.LogicEvaluator):
        self.lower = GlamLower()
        self.interpreter = GlamInterpreter(scheduler)

    def __call__(
        self, prgm_str: str, bindings: dict[Alias, FinchJLTensor], should_optimize: bool
    ):
        ast = parse_glam(prgm_str)

        # namespace = Namespace(ast, [arg.name for arg in ast.args])
        # if should_optimize:
        #     ast = optimize(ast, namespace)

        fl_bindings = {fl_node.Alias(key.name): val for key, val in bindings.items()}
        glam_assembly = self.lower(ast, fl_bindings)
        return self.interpreter(glam_assembly, fl_bindings)
