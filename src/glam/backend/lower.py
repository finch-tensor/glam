from .. import nodes as glm
from .codegen import GlamCodegen


class GlamLower:
    def __init__(self, codegen: GlamCodegen):
        self.codegen = codegen

    def _expr_lower(self, root, loops):
        match root:
            case glm.Literal(val):
                return str(val)
            case glm.Access(tns, idxs):
                if len(idxs) == 0:
                    return tns.name

                # Case the tensor to lazy so that we can compute over the entire graph
                lazy_tns = self.codegen.create_lazy_expr(tns.name)

                # permute the tensor to ensure that the indexes are aligned appropriately
                # and then expand the missing dimension (the dim shown with brackets).
                # i.e. i,k + k,j -> i,(j),k + (i),j,k
                permuted_tns = self.codegen.permute_dims_expr(
                    lazy_tns, [idxs.index(idx) for idx in loops if idx in idxs]
                )
                return self.codegen.expand_dims_expr(
                    permuted_tns, [i for i in range(len(loops)) if loops[i] not in idxs]
                )
            case glm.Call(op, args):
                return self.codegen.op_expr(
                    op.val, [self._expr_lower(arg, loops) for arg in args]
                )
            case _:
                raise Exception(f"[GlamLower.EinsumLower] Unrecognized node: {root}")

    def _stmt_lower(self, root):
        match root:
            case glm.GlamFunction(func_name, args, body):
                return [
                    self.codegen.func_defn(func_name.name, [arg.name for arg in args]),
                    self._stmt_lower(body),
                ]
            case glm.GlamBody(bodies):
                stmt_list = []
                for body in bodies:
                    stmt_list += self._stmt_lower(body)
                return stmt_list

            case glm.GlamLoop(cond, bodies):
                stmt_list = []
                for body in bodies:
                    stmt_list += self._stmt_lower(body)
                return [self.codegen.while_stmt(self._expr_lower(cond, [])), stmt_list]

            case glm.Produces(args):
                return [
                    self.codegen.return_stmt(
                        [self.codegen.compute_lazy_expr(tns.name) for tns in args]
                    )
                ]

            case glm.GlamEinsum(op, tns, idxs, arg):
                loops = sorted(arg.get_idxs())
                assert set(idxs).issubset(loops)
                einsum_res = self._expr_lower(arg, loops)
                if op.val != "overwrite":
                    axis = tuple(i for i in range(len(loops)) if loops[i] not in idxs)
                    einsum_res = self.codegen.red_op_expr(op.val, einsum_res, axis)

                # Permute the dimensions to match the output shape,
                # if the output is more than 1D
                if len(idxs) > 1:
                    dropped = [idx for idx in loops if idx in idxs]
                    einsum_res = self.codegen.permute_dims_expr(
                        einsum_res, [dropped.index(idx) for idx in idxs]
                    )

                # We assume that scalar values are defined in GLAM purely for the
                # purpose of managing loop bounds, in such case we always compute the
                # value in case we are working with lazy tensors.
                # TODO: generalize this assumption
                if len(idxs) == 0 and len(loops) > 0:
                    einsum_res = self.codegen.compute_lazy_expr(einsum_res)
                    # TODO: generalize or move to codegen file
                    einsum_res += ".todense().item()"

                return [self.codegen.assign_stmt(tns.name, einsum_res)]

            case _:
                raise Exception(f"[GlamLower] Unrecognized node: {root}")

    def glam_lower(self, root):
        stmt_list = self._stmt_lower(root)
        return self.codegen.prgm(stmt_list)
