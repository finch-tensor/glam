from .parser import parse_glam
from .backend.finchlite import FinchLiteBackend

class GlamCompiler:
    def __init__(self, backend):
        self.backend = backend
    
    def __call__(self, prgm, *args):
        ast = parse_glam(prgm)

        if isinstance(self.backend, FinchLiteBackend):
            assert len(args) != 0 and isinstance(args[0], dict)
            return self.backend(ast, args[0])
        else:
            raise Exception("Backend not supported!")