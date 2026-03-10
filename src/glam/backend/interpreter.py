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
import finchlite.finch_einsum.nodes as fl


class GlamInterpreter:
    def _evaluate_expr(self, expr: Call, bindings: dict[Alias, FinchJLTensor]):
        operands = []
        for arg in expr.args:
            match arg:
                case Call():
                    operands.append(self._evaluate_expr(arg, bindings))
                case Literal(val):
                    operands.append(val)
                case Access(tns, idxs):
                    if len(idxs) > 0:
                        raise ValueError(
                            "[GlamInterpreter:EvaluateExpr] Only scalars can be used in condition evaluation"
                        )
                    operands.append(bindings[tns].fill_value)
                case _:
                    raise Exception(
                        f"[GlamInterpreter:EvaluateExpr] Unrecognized node: {arg}"
                    )

        return expr.op.val(*operands)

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
                while self._evaluate_expr(cond):
                    for body in bodies:
                        res = self._execute_node(body)
                        if res is not None:
                            return res

            case Produces(args):
                return tuple([bindings[arg] for arg in args])
            case GlamKernel(kernel, input, output):
                # TODO: maybe we dont need the binding[output] here I think it
                # should reuse the buffer if we provide it in as a binding
                bindings[output] = kernel(*[bindings[inp] for inp in input])
                return None
            case _:
                raise Exception(f"[GlamInterpreter] Unrecognized node: {root}")

    def __call__(self, prgm: GlamFunction, bindings: dict[fl.Alias, FinchJLTensor]):
        """
        Usage: GlamInterpreter()(prgm, A=FinchJLTensor(...))
        """
        return self._execute_node(prgm, bindings)
