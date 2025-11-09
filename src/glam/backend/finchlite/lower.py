from finchlite.compile import ExtentFType, dimension, NotationCompiler
import finchlite.finch_assembly as asm
import finchlite.finch_notation as ntn
from finchlite.symbolic import Namespace, Reflector
from finchlite.algebra import overwrite, promote_max, promote_min

import operator

import glam.nodes as glm

import numpy as np

nary_ops = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
    "floor_divide": operator.floordiv,
    "remainder": operator.mod,
    "power": operator.pow,
    "equal": operator.eq,
    "not_equal": operator.ne,
    "less": operator.lt,
    "less_equal": operator.le,
    "greater": operator.gt,
    "greater_equal": operator.ge,
    "bitwise_and": operator.and_,
    "bitwise_or": operator.or_,
    "bitwise_xor": operator.xor,
    "bitwise_left_shift": operator.lshift,
    "bitwise_right_shift": operator.rshift,
    "logical_and": np.logical_and,
    "logical_or": np.logical_or,
    "logical_not": np.logical_not,
    "minimum": promote_min,
    "maximum": promote_max,
    "overwrite": overwrite,
    "logaddexp": np.logaddexp,
}

unary_ops = {
    "positive": operator.pos,
    "negative": operator.neg,
    "bitwise_invert": operator.invert,
    "logical_not": np.logical_not,
    "absolute": operator.abs,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "log1p": np.log1p,
    "log10": np.log10,
    "log2": np.log2,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "asin": np.arcsin,
    "arcsin": np.arcsin,
    "acos": np.arccos,
    "arccos": np.arccos,
    "atan": np.arctan,
    "arctan": np.arctan,
    "asinh": np.arcsinh,
    "arcsinh": np.arcsinh,
    "acosh": np.arccosh,
    "arccosh": np.arccosh,
    "atanh": np.arctanh,
    "arctanh": np.arctanh,
}

reduction_ops = {
    "sum": operator.add,
    "prod": operator.mul,
    "all": np.logical_and,
    "any": np.logical_or,
    "min": promote_min,
    "max": promote_max,
}


class FinchLiteBackend:
    def __init__(self):
        self.namespace = Namespace()
        self.var_type_dict = {}
        self.var_unpack_map = {}
        self.index_set = set()
        self.notation_compiler = NotationCompiler(Reflector())

    def _set_var_type_dict(self, var_type_dict):
        self.var_type_dict = var_type_dict

    def _lower_literal(self, literal):
        if isinstance(literal, int):
            return np.int64(literal)
        elif isinstance(literal, float):
            return np.float64(literal)
        elif literal in unary_ops:
            return unary_ops[literal]
        elif literal in nary_ops:
            return nary_ops[literal]
        elif literal in reduction_ops:
            return reduction_ops[literal]
        else:
            return literal

    def _generate_loop_nest(self, idx_list, loop_bound_var, loop_body):
        if len(idx_list) == 0:
            return loop_body

        return ntn.Loop(
            ntn.Variable(idx_list[0], np.int64),
            ntn.Variable(loop_bound_var, ExtentFType(np.int64, np.int64)),
            self._generate_loop_nest(idx_list[1:], loop_bound_var, loop_body),
        )

    def _get_loop_index_order(self, out_idxs):
        """
        TODO: Figure out why the compiler needs indexes to be in this order
        i, j, k does not work but i, k, j does. Why?
        """
        if len(self.index_set) == 1 or len(out_idxs) == 0:
            index_list = list(list(self.index_set)[0])
            index_list.sort()
            return index_list

        if out_idxs in self.index_set:
            self.index_set.remove(out_idxs)
        index_map = {}
        for idx_tup in list(self.index_set):
            index_map[idx_tup[0]] = idx_tup[-1] if len(idx_tup) > 1 else None

        ptr = out_idxs[0]
        index_list = [out_idxs[0]]
        while (ptr in index_map) and (ptr is not None):
            ptr = index_map[ptr]
            index_list.append(ptr)

        return index_list

    def _einsum_lower(self, root):
        match root:
            case glm.Literal(value):
                return ntn.Literal(self._lower_literal(value))
            case glm.Access(tns, idxs):
                if tns.name not in self.var_unpack_map:
                    self.var_unpack_map[tns.name] = self.namespace.freshen(
                        tns.name, "prime"
                    )

                self.index_set.add(tuple([idx.name for idx in idxs]))
                return ntn.Unwrap(
                    ntn.Access(
                        ntn.Slot(
                            self.var_unpack_map[tns.name], self.var_type_dict[tns.name]
                        ),
                        ntn.Read(),
                        tuple([ntn.Variable(idx.name, np.int64) for idx in idxs]),
                    )
                )
            case glm.Call(op, args):
                return ntn.Call(
                    self._einsum_lower(op),
                    tuple([self._einsum_lower(arg) for arg in args]),
                )
            case glm.GlamEinsum(op, tns, idxs, arg):
                einsum_body = []

                if isinstance(arg, glm.Literal):
                    einsum_body.append(
                        ntn.Assign(
                            ntn.Variable(tns.name, self.var_type_dict[tns.name]),
                            ntn.Call(
                                self._einsum_lower(op),
                                (
                                    ntn.Variable(
                                        tns.name, self.var_type_dict[tns.name]
                                    ),
                                    self._einsum_lower(arg),
                                ),
                            ),
                        )
                    )
                elif isinstance(arg, (glm.Call, glm.Access)):
                    self.var_unpack_map[tns.name] = self.namespace.freshen(
                        tns.name, "prime"
                    )

                    # [Step 1] Identify the loop body
                    # This step is also responsible for populating the var_unpack_map and index_set
                    loop_body = ntn.Block(
                        tuple(
                            [
                                ntn.Increment(
                                    ntn.Access(
                                        ntn.Slot(
                                            self.var_unpack_map[tns.name],
                                            self.var_type_dict[tns.name],
                                        ),
                                        ntn.Update(self._einsum_lower(op)),
                                        tuple(
                                            [
                                                ntn.Variable(idx.name, np.int64)
                                                for idx in idxs
                                            ]
                                        ),
                                    ),
                                    self._einsum_lower(arg),
                                )
                            ]
                        )
                    )

                    # [Step 2] Instantiate a variable to be the nums of vertices
                    # TODO: Should we account for the case of non-square matrices?
                    loop_bound_var = self.namespace.freshen("n")
                    einsum_body.append(
                        ntn.Assign(
                            ntn.Variable(
                                loop_bound_var, ExtentFType(np.int64, np.int64)
                            ),
                            ntn.Call(
                                ntn.Literal(dimension),
                                (
                                    ntn.Variable(
                                        tns.name, self.var_type_dict[tns.name]
                                    ),
                                    ntn.Literal(0),
                                ),
                            ),
                        )
                    )

                    # [Step 3] Unpack the result and all operands
                    for tns_to_unpack in self.var_unpack_map:
                        einsum_body.append(
                            ntn.Unpack(
                                ntn.Slot(
                                    self.var_unpack_map[tns_to_unpack],
                                    self.var_type_dict[tns_to_unpack],
                                ),
                                ntn.Variable(
                                    tns_to_unpack, self.var_type_dict[tns_to_unpack]
                                ),
                            )
                        )

                    einsum_body.append(
                        self._generate_loop_nest(
                            self._get_loop_index_order(
                                tuple([idx.name for idx in idxs])
                            ),
                            loop_bound_var,
                            loop_body,
                        )
                    )

                    # [Step 5] Freeze unpacked output
                    einsum_body.append(
                        ntn.Freeze(
                            ntn.Slot(
                                self.var_unpack_map[tns.name],
                                self.var_type_dict[tns.name],
                            ),
                            self._einsum_lower(op),
                        )
                    )

                    # [Step 6] Repack all unpacked tensors and clear the map
                    for unpacked_tns in self.var_unpack_map:
                        einsum_body.append(
                            ntn.Repack(
                                ntn.Slot(
                                    self.var_unpack_map[unpacked_tns],
                                    self.var_type_dict[unpacked_tns],
                                ),
                                ntn.Variable(
                                    unpacked_tns, self.var_type_dict[unpacked_tns]
                                ),
                            )
                        )
                    self.var_unpack_map.clear()

                    # [Step 7] Return
                    einsum_body.append(
                        ntn.Return(ntn.Variable(tns.name, self.var_type_dict[tns.name]))
                    )
                else:
                    raise Exception("Input AST is not structured correctly.")

                return ntn.Module(
                    tuple(
                        [
                            ntn.Function(
                                ntn.Variable(
                                    "einsum_kernel", self.var_type_dict[tns.name]
                                ),
                                tuple(
                                    [
                                        ntn.Variable(
                                            tns.name, self.var_type_dict[tns.name]
                                        )
                                    ]
                                ),
                                ntn.Block(tuple(einsum_body)),
                            )
                        ]
                    )
                )
            case _:
                raise Exception(f"Unrecognized node: {root}")

    def _glam_lower(self, root):
        match root:
            case glm.GlamEinsum(op, tns, idxs, arg):
                ntn_prgm = self._einsum_lower(root)
                asm_prgm = self.notation_compiler(ntn_prgm)

                # Strip the module/function/block header and trailing return
                if isinstance(arg, glm.Literal):
                    # Simple einsum have lesser to be trimmed
                    return asm_prgm.children[0].children[2].children[:-1]
                else:
                    return asm_prgm.children[0].children[2].children[:-2]
            case glm.Access(tns, idxs):
                # TODO: This only supports 1D at the moment
                return asm.Variable(tns.name, self.var_type_dict[tns.name])
            case glm.Call(op, args):
                return asm.Call(
                    asm.Literal(self._lower_literal(op.val)),
                    tuple([self._glam_lower(arg) for arg in args]),
                )
            case glm.Produces(tns):
                return asm.Return(asm.Variable(tns.name, self.var_type_dict[tns.name]))
            case glm.GlamLoop(cond, bodies):
                glam_loop_body = []
                for body in bodies:
                    stmt = self._glam_lower(body)
                    if isinstance(stmt, list):
                        glam_loop_body += stmt
                    else:
                        glam_loop_body.append(stmt)
                return asm.WhileLoop(
                    self._glam_lower(cond), asm.Block(tuple(glam_loop_body))
                )
            case glm.GlamBody(bodies):
                glam_body = []
                for body in bodies:
                    stmt = self._glam_lower(body)
                    if isinstance(stmt, list):
                        glam_body += stmt
                    else:
                        glam_body.append(stmt)

                return asm.Module(
                    tuple(
                        [
                            asm.Function(
                                asm.Variable(
                                    "glam_kernel", self.var_type_dict["G"]
                                ),  # TODO: remove this hardcode
                                tuple(
                                    [
                                        asm.Variable(
                                            self.namespace.freshen(var_name), var_type
                                        )
                                        for var_name, var_type in self.var_type_dict.items()
                                    ]
                                ),
                                asm.Block(tuple(glam_body)),
                            )
                        ]
                    )
                )
            case _:
                raise Exception(f"Unrecognized node: {root}")

    def __call__(self, root, var_type_dict=None):
        self._set_var_type_dict(var_type_dict)
        asm_prgm = self._glam_lower(root)
        self.var_type_dict.clear()
        return asm_prgm
