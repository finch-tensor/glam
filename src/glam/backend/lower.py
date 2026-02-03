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
        rhs_tns_list = []
        if not isinstance(rhs_expr, (glm.Access, glm.Call)):
            return False

        for rhs_children in rhs_expr.children:
            if isinstance(rhs_children, glm.Access):
                rhs_tns_list.append(rhs_children.tns.name)
        return lhs_tns.name in rhs_tns_list

    def _reorder_loops(self, res_idxs, arg_idxs):
        # For when we figure out how to do this properly
        # Check whether the result idxs are a subset of the arg idxs
        # arg_idx_set = set()
        # for tup in arg_idxs:
        #     for idx in tup:
        #         arg_idx_set.add(idx)
        # assert set(res_idxs).issubset(arg_idx_set)

        # return res_idxs

        loops = sorted(list(set(arg_idxs).union(set(res_idxs))))
        # assert set(res_idxs).issubset(loops)

        # TODO: implement properly and remove this
        if len(loops) == 2:
            val = loops[1]
            loops[1] = loops[0]
            loops[0] = val

        # TODO: implement properly and remove this
        if len(loops) == 3:
            val = loops[0]
            loops[0] = loops[2]
            loops[2] = val
            val = loops[1]
            loops[1] = loops[0]
            loops[0] = val
        return loops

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
                buffer_list = [
                    self.codegen.initialize_buffer(buf, ref_buf)
                    for ref_buf, buf in tuple(self.tmp_buffer_map.items())
                ]
                self.tmp_buffer_map.clear()
                return [
                    self.codegen.func_defn(func_name.name, [arg.name for arg in args]),
                    (buffer_list + body_codegen),
                ]
            case glm.GlamBody(bodies):
                stmt_list = []
                for body in bodies:
                    stmt_list.extend(self._stmt_lower(body))
                return stmt_list

            case glm.GlamLoop(cond, bodies):
                stmt_list = []
                for body in bodies:
                    stmt_list.extend(self._stmt_lower(body))
                return [self.codegen.while_stmt(self._expr_lower(cond)), stmt_list]

            case glm.Produces(args):
                return [self.codegen.return_stmt([tns.name for tns in args])]

            case glm.GlamBufferReset(tns, val):
                return [self.codegen.buffer_reset(tns.name, val)]

            case glm.GlamMaskedEinsum(op, tns, idxs, arg, mask, double_buffer):
                loops = self._reorder_loops(idxs, arg.get_idxs())
                mask_str = self._expr_lower(mask)

                if self._requires_double_buffering(tns, arg):
                    if double_buffer is not None:
                        tmp_buf_name = double_buffer.name
                    else:
                        raise ValueError("Expected double buffer to be preallocated")

                    return [
                        *self.codegen.einsum_stmt(
                            op,
                            tmp_buf_name,
                            idxs,
                            mask_str,
                            self._expr_lower(arg),
                            loops,
                        ),
                        self.codegen.buffer_swap(tns.name, tmp_buf_name),
                    ]
                else:
                    return [
                        *self.codegen.einsum_stmt(
                            op, tns.name, idxs, mask_str, self._expr_lower(arg), loops
                        )
                    ]

            case glm.GlamEinsum(op, tns, idxs, arg):
                loops = self._reorder_loops(idxs, arg.get_idxs())

                if self._requires_double_buffering(tns, arg):
                    if tns.name not in self.tmp_buffer_map:
                        tmp_buf_name = self.namespace.freshen(tns.name)
                        self.tmp_buffer_map[tns.name] = tmp_buf_name
                    else:
                        tmp_buf_name = self.tmp_buffer_map[tns.name]

                    return [
                        *self.codegen.einsum_stmt(
                            op,
                            tmp_buf_name,
                            idxs,
                            None,
                            self._expr_lower(arg),
                            loops,
                        ),
                        self.codegen.buffer_swap(tns.name, tmp_buf_name),
                    ]
                else:
                    return [
                        *self.codegen.einsum_stmt(
                            op, tns.name, idxs, None, self._expr_lower(arg), loops
                        )
                    ]

            case _:
                raise Exception(f"[GlamLower] Unrecognized node: {root}")

    def glam_lower(self, root):
        stmt_list = self._stmt_lower(root)
        return self.codegen.prgm(stmt_list)
