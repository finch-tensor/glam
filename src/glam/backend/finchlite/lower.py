from finchlite.compile import ExtentFType, dimension, NotationCompiler
import finchlite.finch_assembly as asm
import finchlite.finch_notation as ntn
from finchlite.symbolic import Namespace, Reflector
from finchlite.algebra import overwrite, promote_max, promote_min

import operator

import glam.nodes as glm

import numpy as np

# TODO: Write a map from GLAM ops to the operator/numpy ones below
# TODO: convert all literal numbers to np counterparts
nary_ops = {
    "+": operator.add,
    "add": operator.add,
    "-": operator.sub,
    "sub": operator.sub,
    "subtract": operator.sub,
    "*": operator.mul,
    "mul": operator.mul,
    "multiply": operator.mul,
    "/": operator.truediv,
    "div": operator.truediv,
    "divide": operator.truediv,
    "//": operator.floordiv,
    "fld": operator.floordiv,
    "floor_divide": operator.floordiv,
    "%": operator.mod,
    "mod": operator.mod,
    "remainder": operator.mod,
    "**": operator.pow,
    "pow": operator.pow,
    "power": operator.pow,
    "==": operator.eq,
    "eq": operator.eq,
    "equal": operator.eq,
    "!=": operator.ne,
    "ne": operator.ne,
    "not_equal": operator.ne,
    "<": operator.lt,
    "lt": operator.lt,
    "less": operator.lt,
    "<=": operator.le,
    "le": operator.le,
    "less_equal": operator.le,
    ">": operator.gt,
    "gt": operator.gt,
    "greater": operator.gt,
    ">=": operator.ge,
    "ge": operator.ge,
    "greater_equal": operator.ge,
    "&": operator.and_,
    "bitwise_and": operator.and_,
    "|": operator.or_,
    "bitwise_or": operator.or_,
    "^": operator.xor,
    "bitwise_xor": operator.xor,
    "<<": operator.lshift,
    "lshift": operator.lshift,
    "bitwise_left_shift": operator.lshift,
    ">>": operator.rshift,
    "rshift": operator.rshift,
    "bitwise_right_shift": operator.rshift,
    "and": np.logical_and,
    "or": np.logical_or,
    "not": np.logical_not,
    "min": promote_min,
    "max": promote_max,
    "logaddexp": np.logaddexp,
}

unary_ops = {
    "+": operator.pos,
    "pos": operator.pos,
    "positive": operator.pos,
    "-": operator.neg,
    "neg": operator.neg,
    "negative": operator.neg,
    "~": operator.invert,
    "invert": operator.invert,
    "bitwise_invert": operator.invert,
    "not": np.logical_not,
    "logical_not": np.logical_not,
    "abs": operator.abs,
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
    "+": operator.add,
    "add": operator.add,
    "sum": operator.add,
    "*": operator.mul,
    "mul": operator.mul,
    "prod": operator.mul,
    "and": np.logical_and,
    "all": np.logical_and,
    "or": np.logical_or,
    "any": np.logical_or,
    "min": promote_min,
    "minimum": promote_min,
    "max": promote_max,
    "maximum": promote_max,
    "&": operator.and_,
    "bitwise_and": operator.and_,
    "|": operator.or_,
    "bitwise_or": operator.or_,
    "^": operator.xor,
    "bitwise_xor": operator.xor,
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

    def _lower_op(self, op):
        if op in unary_ops:
            return unary_ops[op]
        elif op in nary_ops:
            return nary[op]
        elif op in reduction_ops:
            return reduction_ops[op]
        else:
            return op
    
    def _generate_loop_nest(self, idx_list, loop_bound_var, loop_body):
        if len(idx_list) == 0:
            return loop_body
        
        return ntn.Loop(
            ntn.Variable(idx_list[0], np.int64),
            ntn.Variable(loop_bound_var, ExtentFType(np.int64, np.int64)),
            self._generate_loop_nest(idx_list[1:], loop_bound_var, loop_body)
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
                return ntn.Literal(self._lower_op(value))
            case glm.Access(tns, idxs):
                if tns.name not in self.var_unpack_map:
                    self.var_unpack_map[tns.name] = self.namespace.freshen(tns.name, "prime")
                
                self.index_set.add(tuple([idx.name for idx in idxs]))
                return ntn.Unwrap(
                    ntn.Access(
                        ntn.Slot(self.var_unpack_map[tns.name], self.var_type_dict[tns.name]), 
                        ntn.Read(), 
                        tuple([ntn.Variable(idx.name, np.int64) for idx in idxs])
                    )
                )
            case glm.Call(op, args):
                return ntn.Call(
                    self._einsum_lower(op),
                    tuple([self._einsum_lower(arg) for arg in args])
                )
            case glm.GlamEinsum(op, tns, idxs, arg):
                einsum_body = []

                if isinstance(arg, glm.Literal):
                    einsum_body.append(
                        ntn.Assign(
                            ntn.Variable(tns.name, self.var_type_dict[tns.name]),
                            ntn.Call(
                                self._einsum_lower(op),
                                (ntn.Variable(tns.name, self.var_type_dict[tns.name]), self._einsum_lower(arg)),
                            )
                        )
                    )
                elif isinstance(arg, (glm.Call, glm.Access)):
                    self.var_unpack_map[tns.name] = self.namespace.freshen(tns.name, "prime")

                    # [Step 1] Identify the loop body
                    # This step is also responsible for populating the var_unpack_map and index_set
                    loop_body = ntn.Block(
                        tuple(
                            [
                                ntn.Increment(
                                    ntn.Access(
                                        ntn.Slot(self.var_unpack_map[tns.name], self.var_type_dict[tns.name]),
                                        ntn.Update(self._einsum_lower(op)),
                                        tuple([ntn.Variable(idx.name, np.int64) for idx in idxs]),
                                    ),
                                    self._einsum_lower(arg)
                                )
                            ]
                        )
                    )

                    # [Step 2] Instantiate a variable to be the nums of vertices
                    # TODO: Should we account for the case of non-square matrices?
                    loop_bound_var = self.namespace.freshen("n")
                    einsum_body.append(
                        ntn.Assign(
                            ntn.Variable(loop_bound_var, ExtentFType(np.int64, np.int64)), 
                            ntn.Call(ntn.Literal(dimension), (ntn.Variable(tns.name, self.var_type_dict[tns.name]), ntn.Literal(0)))
                        )
                    )

                    # [Step 3] Unpack the result and all operands
                    for tns_to_unpack in self.var_unpack_map:
                        einsum_body.append(
                            ntn.Unpack(
                                ntn.Slot(self.var_unpack_map[tns_to_unpack], self.var_type_dict[tns_to_unpack]), 
                                ntn.Variable(tns_to_unpack, self.var_type_dict[tns_to_unpack])
                            )
                        )   

                    einsum_body.append(
                        self._generate_loop_nest(
                            self._get_loop_index_order(tuple([idx.name for idx in idxs])), 
                            loop_bound_var, 
                            loop_body
                        )
                    )

                    # [Step 5] Freeze unpacked output
                    einsum_body.append(
                        ntn.Freeze(ntn.Slot(self.var_unpack_map[tns.name], self.var_type_dict[tns.name]), self._einsum_lower(op))
                    )

                    # [Step 6] Repack all unpacked tensors and clear the map
                    for unpacked_tns in self.var_unpack_map:
                        einsum_body.append(
                            ntn.Repack(ntn.Slot(self.var_unpack_map[unpacked_tns], self.var_type_dict[unpacked_tns]), ntn.Variable(unpacked_tns, self.var_type_dict[unpacked_tns]))
                        )
                    self.var_unpack_map.clear()

                    # [Step 7] Return
                    einsum_body.append(
                        ntn.Return(ntn.Variable(tns.name, self.var_type_dict[tns.name]))
                    )
                else:
                    raise Exception("Input AST is not structured correctly.")

                return ntn.Module(
                    tuple([
                            ntn.Function(
                                ntn.Variable("einsum_kernel", self.var_type_dict[tns.name]),
                                tuple([ntn.Variable(tns.name, self.var_type_dict[tns.name])]), 
                                ntn.Block(tuple(einsum_body))
                            )
                        ])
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
                    asm.Literal(self._lower_op(op.val)),
                    tuple([self._glam_lower(arg) for arg in args])
                )
            case glm.Produces(tns):
                return asm.Return(asm.Variable(tns.name, self.var_type_dict[tns.name]))
            case glm.GlamLoop(cond, bodies):
                glam_loop_body = []
                for body in bodies:
                    stmt = self._glam_lower(body)
                    if isinstance(stmt,list):
                        glam_loop_body += stmt
                    else:
                        glam_loop_body.append(stmt)
                return asm.WhileLoop(
                    self._glam_lower(cond),
                    asm.Block(tuple(glam_loop_body))
                )
            case glm.GlamBody(bodies):
                glam_body = []
                for body in bodies:
                    stmt = self._glam_lower(body)
                    if isinstance(stmt,list):
                        glam_body += stmt
                    else:
                        glam_body.append(stmt)

                return asm.Module(
                    tuple([
                        asm.Function(
                            asm.Variable("glam_kernel", self.var_type_dict["G"]), # TODO: remove this hardcode
                            tuple([asm.Variable(self.namespace.freshen(var_name), var_type) for var_name, var_type in self.var_type_dict.items()]),
                            asm.Block(tuple(glam_body))
                        )
                    ])
                )
            case _:
                raise Exception(f"Unrecognized node: {root}")
            
    def __call__(self, root, var_type_dict=None):
        self._set_var_type_dict(var_type_dict)
        asm_prgm = self._glam_lower(root)
        self.var_type_dict.clear()
        return asm_prgm