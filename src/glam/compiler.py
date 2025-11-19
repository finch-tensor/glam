from .parser import parse_glam
from .optimize import optimize
from .codegen.lower import glam_lower


class GlamCompiler:
    def __init__(self, backend):
        self.backend = backend

    def __call__(self, prgm, should_optimize):
        ast = parse_glam(prgm)
        if should_optimize:
            # TODO: The input variable list needs to be inferred from function defn
            ast = optimize(ast, [])

        return glam_lower(ast)
