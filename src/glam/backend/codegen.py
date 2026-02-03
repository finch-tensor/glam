from abc import abstractmethod


class GlamCodegen:
    @abstractmethod
    def literal(self, val): ...

    @abstractmethod
    def access(self, tns, idxs): ...

    @abstractmethod
    def initialize_buffer(self, tns, ref_tns): ...

    @abstractmethod
    def buffer_reset(self, tns_name, val): ...

    @abstractmethod
    def buffer_swap(self, tns, tns_tmp): ...

    @abstractmethod
    def op_expr(self, op, args): ...

    @abstractmethod
    def while_stmt(self, cond): ...

    @abstractmethod
    def return_stmt(self, args): ...

    @abstractmethod
    def einsum_stmt(self, op, tns_name, idxs, mask, loop_body, loops): ...

    @abstractmethod
    def func_defn(self, name, args): ...

    @abstractmethod
    def prgm(self, stmt_list): ...


class JuliaCodegen(GlamCodegen):
    def __init__(self):
        self.feed = "    "
        self.backend_macro = "@finch"

    def _einsum_stmt(self, op, tns_name, idxs, mask, loop_body, loops):
        if len(loops) == 0:
            idx_list = ",".join([idx.name for idx in idxs])
            if op.val != "overwrite":
                if len(op.val) > 1:
                    op_str = f"<<{op.val}>>="
                else:
                    op_str = f"{op.val}="
            else:
                op_str = "="
            if mask is not None:
                return [f"if {mask}", [f"{tns_name}[{idx_list}] {op_str} {loop_body}"]]
            else:
                return [f"{tns_name}[{idx_list}] {op_str} {loop_body}"]
        else:
            return [
                f"for {loops[0]} = _",
                self._einsum_stmt(op, tns_name, idxs, mask, loop_body, loops[1:]),
            ]

    def einsum_stmt(self, op, tns_name, idxs, mask, loop_body, loops):
        return [
            f"{self.backend_macro} begin",
            self._einsum_stmt(op, tns_name, idxs, mask, loop_body, loops),
        ]

    def literal(self, val):
        return str(val)

    def access(self, tns, idxs):
        idx_list = ",".join([idx.name for idx in idxs])
        return f"{tns.name}[{idx_list}]"

    def initialize_buffer(self, tns, ref_tns):
        return f"{tns} = copyto!(similar({ref_tns}),{ref_tns})"

    def buffer_reset(self, tns_name, val):
        return f"{self.backend_macro} {tns_name} .= {val}"

    def buffer_swap(self, tns, tns_tmp):
        return f"{tns}, {tns_tmp} = {tns_tmp}, {tns}"

    def op_expr(self, op, args):
        if len(args) == 1:
            return f"{op} {args[0]}"
        elif len(args) == 2:
            return f"{args[0]} {op} {args[1]}"
        else:
            ValueError("Operation requires atleast 1 or 2 arguments.")

    def while_stmt(self, cond):
        return f"while {cond}"

    def return_stmt(self, args):
        ret_list = ",".join(args)
        return f"return {ret_list}"

    def func_defn(self, name, args):
        arg_str = ",".join(args)
        return f"function {name}({arg_str})"

    def _prgm(self, stmt_list, feed_cnt):
        prgm_str = ""
        for stmt in stmt_list:
            if isinstance(stmt, list):
                prgm_str += f"{self._prgm(stmt, feed_cnt + 1)}{feed_cnt*self.feed}end\n"
            else:
                prgm_str += f"{feed_cnt*self.feed}{stmt}\n"
        return prgm_str

    def prgm(self, stmt_list):
        return self._prgm(stmt_list, 0).rstrip("\n")
