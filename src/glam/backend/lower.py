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
import finchlite.finch_einsum.nodes as fl


class GlamLower:
    def __init__(self, scheduler):
        self.scheduler = scheduler

    def _get_tns_in_expr(self, expr) -> tuple[Alias, ...]:
        match expr:
            case Literal(_):
                return None
            case Access(tns, _):
                return tns
            case Call(_, args):
                res = [self._get_tns_in_expr(arg) for arg in args]
                return list(filter(lambda item: item is not None, res))
            case _:
                raise Exception(f"[GlamGetTnsInExpr] Unrecognized node: {expr}")

    def _translate_to_finch_logic(self, expr) -> fl.EinsumNode:
        match expr:
            case Literal(val):
                return fl.Literal(val)
            case Index(name):
                return fl.Index(name)
            case Alias(name):
                return fl.Alias(name)
            case Access(tns, idxs):
                return fl.Access(
                    self._translate_to_finch_logic(tns),
                    [self._translate_to_finch_logic(idx) for idx in idxs],
                )
            case Call(op, args):
                return fl.Call(
                    self._translate_to_finch_logic(op),
                    [self._translate_to_finch_logic(arg) for arg in args],
                )
            case _:
                raise Exception(f"[GlamTranslate] Unrecognized node: {expr}")

    def _stmt_lower(self, root: GlamNode) -> GlamNode:
        match root:
            case GlamFunction(func_name, args, body):
                return GlamFunction(func_name, args, self._stmt_lower(body))
            case GlamBody(bodies):
                return GlamBody(tuple([self._stmt_lower(body) for body in bodies]))
            case GlamLoop(cond, bodies):
                return GlamLoop(
                    cond, tuple([self._stmt_lower(body) for body in bodies])
                )
            case Produces(args):
                return Produces(args)
            case GlamEinsum(op, tns, idxs, arg):
                ein_prgm = fl.Plan(
                    (
                        fl.Einsum(
                            self._translate_to_finch_logic(op),
                            self._translate_to_finch_logic(tns),
                            [self._translate_to_finch_logic(idx) for idx in idxs],
                            self._translate_to_finch_logic(arg),
                        ),
                        fl.Produces((self._translate_to_finch_logic(tns),)),
                    )
                )
                return GlamKernel(
                    self.scheduler(ein_prgm)[0],
                    self._get_tns_in_expr(arg),
                    self._translate_to_finch_logic(tns),
                )
            case _:
                raise Exception(f"[GlamLower] Unrecognized node: {root}")

    def __call__(self, root: GlamFunction) -> GlamFunction:
        return self._stmt_lower(root)
