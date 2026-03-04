from ..nodes import (
    GlamFunction,
    GlamBody,
    GlamNode,
    GlamLoop,
    Produces,
    GlamEinsum,
    Literal,
    Index,
    Alias,
    Access,
    Call,
    GlamKernel,
)
from finch.tensor import FinchJLTensor


class GlamInterpreter:
    def _execute_node(self, root: GlamNode, bindings: dict[Alias, FinchJLTensor]):
        match root:
            case GlamFunction(_, args, body):
                return self._execute_node(body)
            case GlamBody(bodies):
                for body in bodies:
                    res = self._execute_node(body)
                    if res is not None:
                        return res
            case GlamLoop(cond, bodies):
                # TODO: Figure out a way to evaluate condition
                n = 0
                while n is 0:
                    for body in bodies:
                        res = self._execute_node(body)
                        if res is not None:
                            return res
                    n = 1
            case Produces(args):
                return tuple([bindings[arg] for arg in args])
            case GlamKernel(kernel, input, output):
                # TODO: maybe we dont need the binding[output] here I think it
                # should reuse the buffer if we provide it in as a binding
                bindings[output] = kernel(*[bindings[inp] for inp in input])
                return None
            case _:
                raise Exception(f"[GlamInterpreter] Unrecognized node: {root}")

    def __call__(self, prgm: GlamFunction, **kwargs):
        """
        Usage: GlamInterpreter()(prgm, A=FinchJLTensor(...))
        """
        bindings = {Alias(k): v for k, v in kwargs.items()}
        return self._execute_node(prgm, bindings)
