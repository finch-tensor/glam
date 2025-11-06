from . import nodes as glm
import finchlite.finch_notation as ntn
from finchlite.symbolic import Namespace, Reflector
from finchlite.compile import ExtentFType, dimension, NotationCompiler
import finchlite.finch_assembly as asm
import numpy as np

class GlamCompiler:
    def __init__(self, var_type):
        self.var_type = var_type
        self.namespace = Namespace()
        self.var_unpack_map = {}
        self.index_set = set()
        self.notation_compiler = NotationCompiler(Reflector())
    
    def _generate_loop_nest(self, idx_list, loop_bound_var, loop_body):
        if len(idx_list) == 0:
            return loop_body
        
        return ntn.Loop(
            ntn.Variable(idx_list[0], np.int64),
            ntn.Variable(loop_bound_var, ExtentFType(np.int64, np.int64)),
            self._generate_loop_nest(idx_list[1:], loop_bound_var, loop_body)
        )

    def _einsum_lower(self, root):
        match root:
            case glm.Literal(value):
                return ntn.Literal(value)
            case glm.Access(tns, idxs):
                if tns.name not in self.var_unpack_map:
                    self.var_unpack_map[tns.name] = self.namespace.freshen(tns.name, "prime")
                
                for idx in idxs:
                    self.index_set.add(idx.name)

                return ntn.Unwrap(
                    ntn.Access(
                        ntn.Slot(self.var_unpack_map[tns.name], self.var_type[tns.name]), 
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
                            ntn.Variable(tns.name, self.var_type[tns.name]),
                            ntn.Call(
                                self._einsum_lower(op),
                                (ntn.Variable(tns.name, self.var_type[tns.name]), self._einsum_lower(arg)),
                            )
                        )
                    )
                elif isinstance(arg, glm.Call):
                    self.var_unpack_map[tns.name] = self.namespace.freshen(tns.name, "prime")

                    # [Step 1] Identify the loop body
                    # This step is also responsible for populating the var_unpack_map and index_set
                    # TODO: Confirm if using ntn.Increment here is correct always (should we use assign for =)?
                    loop_body = ntn.Block(
                        tuple(
                            [
                                ntn.Increment(
                                    ntn.Access(
                                        ntn.Slot(self.var_unpack_map[tns.name], self.var_type[tns.name]),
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
                            ntn.Call(ntn.Literal(dimension), (ntn.Variable(tns.name, self.var_type[tns.name]), ntn.Literal(0)))
                        )
                    )

                    # [Step 3] Unpack the result and all operands
                    for tns_to_unpack in self.var_unpack_map:
                        einsum_body.append(
                            ntn.Unpack(
                                ntn.Slot(self.var_unpack_map[tns_to_unpack], self.var_type[tns_to_unpack]), 
                                ntn.Variable(tns_to_unpack, self.var_type[tns_to_unpack])
                            )
                        )   

                    index_list = list(self.index_set)
                    index_list.sort()
                    einsum_body.append(
                        self._generate_loop_nest(index_list, loop_bound_var, loop_body)
                    )

                    # [Step 5] Freeze unpacked output
                    einsum_body.append(
                        ntn.Freeze(ntn.Slot(self.var_unpack_map[tns.name], self.var_type[tns.name]), self._einsum_lower(op))
                    )

                    # [Step 6] Repack all unpacked tensors and clear the map
                    for unpacked_tns in self.var_unpack_map:
                        einsum_body.append(
                            ntn.Repack(ntn.Slot(self.var_unpack_map[unpacked_tns], self.var_type[tns.name]), ntn.Variable(unpacked_tns, self.var_type[unpacked_tns]))
                        )
                    self.var_unpack_map.clear()

                    # [Step 7] Return
                    einsum_body.append(
                        ntn.Return(ntn.Variable(tns.name, self.var_type[tns.name]))
                    )
                elif isinstance(arg, glm.Access):
                    # TODO: pending
                    raise NotImplementedError()
                else:
                    raise Exception("Input AST is not structured correctly.")

                return ntn.Module(
                    tuple([
                            ntn.Function(
                                ntn.Variable("einsum_kernel", self.var_type[tns.name]),
                                tuple([ntn.Variable(tns.name, self.var_type[tns.name])]), 
                                ntn.Block(tuple(einsum_body))
                            )
                        ])
                )
            case _:
                raise Exception(f"Unrecognized node: {root}")
    
    def __call__(self, root):
        match root:
            case glm.GlamEinsum(op, tns, idxs, arg):
                ntn_prgm = self._einsum_lower(root)
                asm_prgm = self.notation_compiler(ntn_prgm)

                # Strip the module/function/block header and trailing return
                if isinstance(root.arg, glm.Literal):
                    return asm_prgm.children[0].children[2].children[:-1]
                else:
                    return asm_prgm.children[0].children[2].children[:-2]
            case glm.Access(tns, idxs):
                # TODO: This only supports 1D at the moment
                return asm.Variable(tns.name, self.var_type[tns.name])
            case glm.Call(op, args):
                return asm.Call(
                    asm.Literal(op.val),
                    tuple([self(arg) for arg in args])
                )
            case glm.Produces(tns):
                return asm.Return(asm.Variable(tns.name, self.var_type[tns.name]))
            case glm.GlamLoop(cond, bodies):
                glam_loop_body = []
                for body in bodies:
                    stmt = self(body)
                    if isinstance(stmt,list):
                        glam_loop_body += stmt
                    else:
                        glam_loop_body.append(stmt)
                return asm.WhileLoop(
                    self(cond),
                    asm.Block(tuple(glam_loop_body))
                )
            case glm.GlamBody(bodies):
                glam_body = []
                for body in bodies:
                    stmt = self(body)
                    if isinstance(stmt,list):
                        glam_body += stmt
                    else:
                        glam_body.append(stmt)

                # TODO: Change the G,N hardcoded part
                self.namespace.freshen("G")
                self.namespace.freshen("N")
                return asm.Module(
                    tuple([
                        asm.Function(
                            asm.Variable("glam_kernel", self.var_type["G"]),
                            (asm.Variable("G", self.var_type["G"]), asm.Variable("N", self.var_type["N"]), asm.Variable("t", self.var_type["t"])),
                            asm.Block(tuple(glam_body))
                        )
                    ])
                )
            case _:
                raise Exception(f"Unrecognized node: {root}")
