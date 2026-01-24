from .parser import parse_glam
from .optimize import optimize
from .backend.lower import GlamLower
from .backend.codegen import GlamCodegen
from .symbolic.environment import Namespace


class GlamCompiler:
    def __init__(self, codegen: GlamCodegen):
        self.codegen = codegen

    def __call__(self, prgm_str, should_optimize):
        ast = parse_glam(prgm_str)
        namespace = Namespace(ast, [arg.name for arg in ast.args])

        if should_optimize:
            ast = optimize(ast, namespace)

        backend = GlamLower(self.codegen, namespace)
        return backend.glam_lower(ast)
