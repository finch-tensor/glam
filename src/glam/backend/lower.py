from ..nodes import (
    GlamEinsumExpr,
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
import finchlite.finch_logic as lgc

from finch.tensor import FinchJLTensor


class GlamLower:
    def __init__(self):
        pass

    def _get_tns_in_expr(self, expr: GlamEinsumExpr) -> tuple[Alias, ...]:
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
            
    def _get_idxs_in_call(self, expr: GlamEinsumExpr) -> set[Index]:
        idx_set = set()
        match expr:
            case Access(_, idxs):
                return set(idxs)
                
            case Call(_, args):
                for arg in args:
                    idx_set = idx_set | self._get_idxs_in_call(arg)
        
        return idx_set

    def _translate_to_finch_logic(self, expr) -> fl.EinsumNode:
        match expr:
            case Literal(val):
                return lgc.Literal(val)
            case Index(name):
                return lgc.Field(name)
            case Alias(name):
                return lgc.Alias(name)
            case Access(tns, idxs):
                return lgc.Table(
                    self._translate_to_finch_logic(tns),
                    tuple([self._translate_to_finch_logic(idx) for idx in idxs]),
                )
            case Call(op, args):
                return lgc.MapJoin(
                    self._translate_to_finch_logic(op),
                    tuple([self._translate_to_finch_logic(arg) for arg in args]),
                )
            case _:
                raise Exception(f"[GlamTranslate] Unrecognized node: {expr}")

    def _stmt_lower(
        self, root: GlamNode, bindings: dict[fl.Alias, FinchJLTensor]
    ) -> GlamNode:
        match root:
            case GlamFunction(func_name, args, body):
                return GlamFunction(func_name, args, self._stmt_lower(body, bindings))
            case GlamBody(bodies):
                return GlamBody(
                    tuple([self._stmt_lower(body, bindings) for body in bodies])
                )
            case GlamLoop(cond, bodies):
                return GlamLoop(
                    cond, tuple([self._stmt_lower(body, bindings) for body in bodies])
                )
            case Produces(args):
                return Produces(args)
            case GlamEinsum(op, tns, idxs, arg):

                # TODO: should the init always be 0?
                init = 0

                idx_to_reduce = [idx for idx in self._get_idxs_in_call(arg) if idx not in idxs]
                ein_prgm = lgc.Plan(
                    (
                        lgc.Query(
                            self._translate_to_finch_logic(tns),
                            lgc.Aggregate(
                                self._translate_to_finch_logic(op),
                                lgc.Literal(init),
                                self._translate_to_finch_logic(arg),
                                tuple(
                                    [
                                        self._translate_to_finch_logic(idx)
                                        for idx in idx_to_reduce
                                    ]
                                ),
                            ),
                        ),
                        lgc.Produces((self._translate_to_finch_logic(tns),)),
                    )
                )
                return GlamKernel(
                    ein_prgm,
                    [lgc.Alias(t.name) for t in self._get_tns_in_expr(arg)],
                    lgc.Alias(tns.name),
                )
            case _:
                raise Exception(f"[GlamLower] Unrecognized node: {root}")

    def __call__(
        self, root: GlamFunction, bindings: dict[fl.Alias, FinchJLTensor]
    ) -> GlamFunction:
        return self._stmt_lower(root, bindings)
