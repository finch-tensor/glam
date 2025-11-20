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
                dim = [i for i in range(len(loops)) if loops[i] not in idxs]
                return self.codegen.expand_dims_stmt(tns.name, dim)
            case glm.Call(op, args):
                return self.codegen.op_stmt(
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
                return [self.codegen.return_stmt([tns.name for tns in args])]

            case glm.GlamEinsum(op, tns, idxs, arg):
                loops = sorted(arg.get_idxs())
                assert set(idxs).issubset(loops)
                einsum_res = self._expr_lower(arg, loops)
                if op.val != "overwrite":
                    axis = tuple(i for i in range(len(loops)) if loops[i] not in idxs)
                    einsum_res = self.codegen.red_op_stmt(op.val, einsum_res, axis)

                stmt_list = []
                if len(loops) > 0:
                    stmt_list.append(self.codegen.create_lazy_stmt(tns.name))
                    einsum_res = self.codegen.compute_lazy_stmt(einsum_res)

                stmt_list.append(self.codegen.assign_stmt(tns.name, einsum_res))
                return stmt_list

            case _:
                raise Exception(f"[GlamLower] Unrecognized node: {root}")

    def glam_lower(self, root):
        stmt_list = self._stmt_lower(root)
        return self.codegen.prgm(stmt_list)
