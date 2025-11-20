from abc import abstractmethod


class GlamCodegen:
    @abstractmethod
    def expand_dims_expr(self, arg, dim): ...

    @abstractmethod
    def permute_dims_expr(self, arg, axis): ...

    @abstractmethod
    def op_expr(self, op, args): ...

    @abstractmethod
    def red_op_expr(self, op, arg, axis): ...

    @abstractmethod
    def while_stmt(self, cond): ...

    @abstractmethod
    def return_stmt(self, args): ...

    @abstractmethod
    def create_lazy_stmt(self, var): ...

    @abstractmethod
    def assign_stmt(self, lhs, rhs, is_lazy=False): ...

    @abstractmethod
    def compute_lazy_expr(self, var): ...

    @abstractmethod
    def func_defn(name, args): ...

    @abstractmethod
    def prgm(self, stmt_list): ...


class PythonCodegen(GlamCodegen):
    def __init__(self):
        # TODO: This needs to be namespace.freshen'd
        self.module_alias = "xp"
        self.feed = "    "

    def expand_dims_expr(self, arg, dim):
        return f"{self.module_alias}.expand_dims({arg}, {dim})"

    def permute_dims_expr(self, arg, axis):
        return f"{self.module_alias}.permute_dims({arg}, {axis})"

    def op_expr(self, op, args):
        args_str = ",".join(args)
        return f"{self.module_alias}.{op}({args_str})"

    def red_op_expr(self, op, arg, axis):
        return f"{self.module_alias}.{op}({arg}, axis={str(axis)})"

    def while_stmt(self, cond):
        return f"while {cond}:"

    def return_stmt(self, args):
        ret_list = ",".join(args)
        return f"return {ret_list}"

    def create_lazy_stmt(self, var):
        return f"{var} = {self.module_alias}.lazy({var})"

    def compute_lazy_expr(self, var):
        return f"{self.module_alias}.compute({var})"

    def assign_stmt(self, lhs, rhs):
        return f"{lhs} = {rhs}"

    def func_defn(self, name, args):
        args.insert(0, self.module_alias)
        arg_str = ",".join(args)
        return f"def {name}({arg_str}):"

    def _prgm(self, stmt_list, feed_cnt):
        prgm_str = ""
        for stmt in stmt_list:
            if isinstance(stmt, list):
                prgm_str += self._prgm(stmt, feed_cnt + 1)
            else:
                prgm_str += f"{feed_cnt*self.feed}{stmt}\n"
        return prgm_str

    def prgm(self, stmt_list):
        return self._prgm(stmt_list, 0).rstrip("\n")
