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
    
    def _generate_loop_nest(self, index_list, loop_bound_var, loop_body):
        if len(index_list) == 0:
            return loop_body
        
        return ntn.Loop(
            ntn.Variable(index_list[0], np.int64),
            ntn.Variable(loop_bound_var, ExtentFType(np.int64, np.int64)),
            self._generate_loop_nest(index_list[1:], loop_bound_var, loop_body)
        )

    def __call__(self, root):
        match root:
            case glm.Literal(value):
                return ntn.Literal(value)
            case glm.Access(tns, idxs):
                return ntn.Unwrap(
                    ntn.Access(
                        ntn.Slot(self.var_unpack_map[tns.name], self.graph_ftype), 
                        ntn.Read(), 
                        tuple([ntn.Variable(idx.name, np.int64) for idx in idxs])
                    )
                )
            case glm.Call(op, args):
                return ntn.Call(
                    op,
                    tuple([self(arg) for arg in args])
                )
            case glm.GlamEinsum(op, tns, idxs, arg):
                # TODO: This could also be an access, so add logic to handle that case
                assert isinstance(arg, glm.Call)

                einsum_body = []

                # [Step 1] Instantiate a variable to be the nums of vertices
                # TODO: Should we account for the case of non-square matrices?
                loop_bound_var = self.namespace.freshen("n")
                einsum_body.append(
                    ntn.Assign(
                        ntn.Variable(loop_bound_var, ExtentFType(np.int64, np.int64)), 
                        ntn.Call(ntn.Literal(dimension), (ntn.Variable(tns.name, self.graph_ftype), ntn.Literal(0)))
                    )
                )

                # [Step 2] Unpack the result and all operands
                self.var_unpack_map[tns.name] = self.namespace.freshen(tns.name)
                einsum_body.append(
                    ntn.Unpack(
                        ntn.Slot(self.var_unpack_map[tns.name], self.graph_ftype), 
                        ntn.Variable(tns.name, self.graph_ftype))
                )
                for arg in arg.args:
                    if arg.tns.name not in self.var_unpack_map:
                        self.var_unpack_map[arg.tns.name] = self.namespace.freshen(arg.tns.name)
                        einsum_body.append(
                            ntn.Unpack(
                                ntn.Slot(self.var_unpack_map[arg.tns.name], self.graph_ftype), 
                                ntn.Variable(arg.tns.name, self.graph_ftype)
                            )
                        )

                # [Step 3] Identify the loop body
                # TODO: Confirm if using ntn.Increment here is correct always (should we use assign for =)?
                loop_body = ntn.Block(
                    tuple(
                        ntn.Increment(
                            ntn.Access(
                                ntn.Slot(self.var_unpack_map[tns.name], self.graph_ftype),
                                ntn.Update(op),
                                tuple([ntn.Variable(idx.name, np.int64) for idx in idxs]),
                            ),
                            self(arg)
                        )
                    )
                )
                
                # [Step 4] Walk through the einsum expression and build a list of indices
                index_list = []
                for idx in idxs:
                    index_list.append(idx.name)
                for arg in arg.args:
                    for idx in arg.idxs:
                        index_list.append(idx.name)
                einsum_body.append(
                    self._generate_loop_nest(index_list, loop_bound_var, loop_body)
                )

                # [Step 5] Freeze unpacked output
                einsum_body.append(
                    ntn.Freeze(ntn.Slot(self.var_unpack_map[tns.name], self.graph_ftype), op)
                )

                # [Step 6] Repack all unpacked tensors and clear the map
                for unpacked_tns in self.var_unpack_map:
                    einsum_body.append(
                        ntn.Repack(self.var_unpack_map[unpacked_tns], unpacked_tns)
                    )
                self.var_unpack_map.clear()

                # [Step 7] Return
                einsum_body.append(
                    ntn.Return(tns.name)
                )

                return ntn.Block(tuple(einsum_body))
            case _:
                raise Exception(f"Unrecognized node: {root}")