from .parser import parse_glam
from .optimize import optimize
from .backend.lower import GlamLower
from .backend.codegen import GlamCodegen
from .symbolic.environment import Namespace


class GlamCompiler:
    def __init__(self, codegen: GlamCodegen):
        self.backend = GlamLower(codegen)

    def __call__(self, prgm, should_optimize):
        ast = parse_glam(prgm)
        # TODO: The input variable list needs to be inferred from function defn
        namespace = Namespace(ast)

        if should_optimize:
            ast = optimize(ast, namespace)

        return self.backend.glam_lower(ast)
