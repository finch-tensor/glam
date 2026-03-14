from ..nodes import (
    GlamExpression,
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
import finchlite.finch_einsum.nodes as fl
import finchlite.finch_logic as lgc

from finch.tensor import FinchJLTensor


class Glam2FinchLogicLowerer:
    def __init__(self):
        pass

    def _get_tns_in_expr(self, expr: GlamExpression) -> tuple[Alias, ...]:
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

    def _get_idxs_in_call(self, expr: GlamExpression) -> set[Index]:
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
            case Function(func_name, args, body):
                return Function(func_name, args, self._stmt_lower(body, bindings))
            case Body(bodies):
                return Body(
                    tuple([self._stmt_lower(body, bindings) for body in bodies])
                )
            case Loop(cond, bodies):
                return Loop(
                    cond, tuple([self._stmt_lower(body, bindings) for body in bodies])
                )
            case Produces(args):
                return Produces(args)
            case Einsum(op, tns, idxs, arg):

                # TODO: should the init always be 0?
                init = 0

                idx_to_reduce = [
                    idx for idx in self._get_idxs_in_call(arg) if idx not in idxs
                ]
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
                raise Exception(f"[Glam2FinchLogicLowerer] Unrecognized node: {root}")

    def __call__(
        self, root: Function, bindings: dict[fl.Alias, FinchJLTensor]
    ) -> Function:
        return self._stmt_lower(root, bindings)
