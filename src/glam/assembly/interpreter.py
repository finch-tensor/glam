from ..frontend.nodes import (
    Function,
    Body,
    GlamNode,
    Loop,
    Produces,
    Einsum,
    Literal,
    Index,
    Alias,
    Access,
    Call,
    GlamKernel,
)
from finch.tensor import FinchJLTensor
import finchlite.finch_einsum.nodes as fl
import finchlite.finch_logic as lgc
from finch.julia import jl


class GlamInterpreter:
    def __init__(self, scheduler):
        self.scheduler = scheduler

    def _evaluate_expr(
        self, expr: Call, bindings: dict[lgc.nodes.Alias, FinchJLTensor]
    ):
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

                    lgc_tns = lgc.nodes.Alias(tns.name)
                    if lgc_tns not in bindings:
                        raise ValueError(
                            f"binding for {lgc_tns.name} missing in input bindings."
                        )

                    operands.append(bindings[lgc_tns].fill_value)
                case _:
                    raise Exception(
                        f"[GlamInterpreter:EvaluateExpr] Unrecognized node: {arg}"
                    )

        return expr.op.val(*operands)

    def _execute_node(
        self, root: GlamNode, bindings: dict[lgc.nodes.Alias, FinchJLTensor]
    ):
        match root:
            case Function(_, args, body):
                return self._execute_node(body, bindings)
            case Body(bodies):
                for body in bodies:
                    res = self._execute_node(body, bindings)
                    if res is not None:
                        return res
            case Loop(cond, bodies):
                while self._evaluate_expr(cond, bindings):
                    for body in bodies:
                        res = self._execute_node(body, bindings)

                    # TODO: remove this since its a temporary addition to handle loop bounds
                    bindings[lgc.Alias("n")] = FinchJLTensor(
                        jl.Scalar(bindings[lgc.Alias("n")].fill_value - 1)
                    )

            case Produces(args):
                return tuple([bindings[lgc.Alias(arg.name)] for arg in args])
            case GlamKernel(ein_prgm, input, output):
                self.scheduler(
                    ein_prgm,
                    {k: v for k, v in bindings.items() if (k == output or k in input)},
                )
                return bindings[output]
            case _:
                raise Exception(f"[GlamInterpreter] Unrecognized node: {root}")

    def __call__(self, prgm: Function, bindings: dict[lgc.nodes.Alias, FinchJLTensor]):
        """
        Usage: GlamInterpreter()(prgm, A=FinchJLTensor(...))
        """
        return self._execute_node(prgm, bindings)
