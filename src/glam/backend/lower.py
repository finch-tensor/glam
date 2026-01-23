from .. import nodes as glm
from .codegen import GlamCodegen
from ..symbolic.environment import Namespace


class GlamLower:
    def __init__(self, codegen: GlamCodegen, namespace: Namespace):
        self.codegen = codegen
        self.namespace = namespace

        # (tmp_buffer, ref_buffer) pairs
        self.tmp_buffer_map = {}

    def _requires_double_buffering(self, lhs_tns, rhs_expr):
        pass

    def _expr_lower(self, root):
        match root:
            case glm.Literal(val):
                return self.codegen.literal(val)
            case glm.Access(tns, idxs):
                return self.codegen.access(tns, idxs)
            case glm.Call(op, args):
                return self.codegen.op_expr(
                    op.val, [self._expr_lower(arg) for arg in args]
                )
            case _:
                raise Exception(f"[GlamLower.EinsumLower] Unrecognized node: {root}")

    def _stmt_lower(self, root):
        match root:
            case glm.GlamFunction(func_name, args, body):
                body_codegen = self._stmt_lower(body)
                buffer_list = tuple(self.tmp_buffer_map.items)
                self.tmp_buffer_list.clear()
                return [
                    self.codegen.func_defn(func_name.name, [arg.name for arg in args]),
                    *[
                        self.codegen.initalize_buffer(buf, ref_buf)
                        for buf, ref_buf in buffer_list
                    ],
                    body_codegen,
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
                return [self.codegen.while_stmt(self._expr_lower(cond)), stmt_list]

            case glm.Produces(args):
                return [self.codegen.return_stmt([tns.name for tns in args])]

            case glm.GlamEinsum(op, tns, idxs, arg):
                loops = sorted(arg.get_idxs())
                assert set(idxs).issubset(loops)

                if self._requires_double_buffering(tns, arg):
                    if tns.name not in self.tmp_buffer_map:
                        tmp_buf_name = self.namespace.freshen(tns + "_next")
                        self.tmp_buffer_list[tns.name] = tmp_buf_name
                    else:
                        tmp_buf_name = self.tmp_buffer_map[tns.name]

                    return [
                        self.codegen.einsum_stmt(
                            op, tns, idxs, self._expr_lower(arg)
                        ),
                        self.codegen.buffer_swap(tns.name, tmp_buf_name),
                    ]
                else:
                    return [
                        self.codegen.einsum_stmt(
                            op, tns.name, idxs, self._expr_lower(arg)
                        )
                    ]

            case _:
                raise Exception(f"[GlamLower] Unrecognized node: {root}")

    def glam_lower(self, root):
        stmt_list = self._stmt_lower(root)
        return self.codegen.prgm(stmt_list)
