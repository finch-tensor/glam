from . import nodes as glm
import finchlite.finch_notation as ntn
from finchlite.symbolic import Namespace
from finchlite.compile import ExtentFType, dimension
import numpy as np

class GlamCompiler:
    def __init__(self, graph_ftype):
        self.graph_ftype = graph_ftype
        self.namespace = Namespace()
        self.var_unpack_map = {}
        self.index_set = set()
    
    def _generate_loop_nest(self, idx_list, loop_bound_var, loop_body):
        if len(idx_list) == 0:
            return loop_body
        
        return ntn.Loop(
            ntn.Variable(idx_list[0], np.int64),
            ntn.Variable(loop_bound_var, ExtentFType(np.int64, np.int64)),
            self._generate_loop_nest(idx_list[1:], loop_bound_var, loop_body)
        )

    def __call__(self, root):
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
                        ntn.Slot(self.var_unpack_map[tns.name], self.graph_ftype), 
                        ntn.Read(), 
                        tuple([ntn.Variable(idx.name, np.int64) for idx in idxs])
                    )
                )
            case glm.Call(op, args):
                return ntn.Call(
                    self(op),
                    tuple([self(arg) for arg in args])
                )
            case glm.GlamEinsum(op, tns, idxs, arg):
                # TODO: This could also be an access, so add logic to handle that case
                assert isinstance(arg, glm.Call)

                einsum_body = []
                self.var_unpack_map[tns.name] = self.namespace.freshen(tns.name, "prime")

                # [Step 1] Identify the loop body
                # This step is also responsible for populating the var_unpack_map and index_set
                # TODO: Confirm if using ntn.Increment here is correct always (should we use assign for =)?
                loop_body = ntn.Block(
                    tuple(
                        [
                            ntn.Increment(
                                ntn.Access(
                                    ntn.Slot(self.var_unpack_map[tns.name], self.graph_ftype),
                                    ntn.Update(self(op)),
                                    tuple([ntn.Variable(idx.name, np.int64) for idx in idxs]),
                                ),
                                self(arg)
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
                        ntn.Call(ntn.Literal(dimension), (ntn.Variable(tns.name, self.graph_ftype), ntn.Literal(0)))
                    )
                )

                # [Step 3] Unpack the result and all operands
                for tns_to_unpack in self.var_unpack_map:
                    einsum_body.append(
                        ntn.Unpack(
                            ntn.Slot(self.var_unpack_map[tns_to_unpack], self.graph_ftype), 
                            ntn.Variable(tns_to_unpack, self.graph_ftype)
                        )
                    )   

                index_list = list(self.index_set)
                index_list.sort()
                einsum_body.append(
                    self._generate_loop_nest(index_list, loop_bound_var, loop_body)
                )

                # [Step 5] Freeze unpacked output
                einsum_body.append(
                    ntn.Freeze(ntn.Slot(self.var_unpack_map[tns.name], self.graph_ftype), self(op))
                )

                # [Step 6] Repack all unpacked tensors and clear the map
                for unpacked_tns in self.var_unpack_map:
                    einsum_body.append(
                        ntn.Repack(ntn.Slot(self.var_unpack_map[unpacked_tns], self.graph_ftype), ntn.Variable(unpacked_tns, self.graph_ftype))
                    )
                self.var_unpack_map.clear()

                # [Step 7] Return
                einsum_body.append(
                    ntn.Return(ntn.Variable(tns.name, self.graph_ftype))
                )

                return ntn.Module(
                    tuple([
                            ntn.Function(
                                ntn.Variable("einsum_kernel", self.graph_ftype),
                                tuple([ntn.Variable(tns.name, self.graph_ftype)]), 
                                ntn.Block(tuple(einsum_body))
                            )
                        ])
                )
                        
            case _:
                raise Exception(f"Unrecognized node: {root}")