import glam.nodes as glm
import finch

class FinchBackend:
    def __init__(self):
        self.xp = finch
        self.var_map = {}

    def _einsum_lower(self, root, loops, kwargs):
        match root:
            case glm.Literal(value):
                # Create a scalar array with the same shape as needed
                shape = [1] * len(loops)
                return self.xp.full(shape, value)
            case glm.Access(tns, idxs):
                assert len(idxs) == len(set(idxs))
                perm = [idxs.index(idx) for idx in loops if idx in idxs]
                tns = self.xp.transpose(kwargs[tns], perm)
                return self.xp.expand_dims(
                    tns, [i for i in range(len(loops)) if loops[i] not in idxs]
                )
            case glm.Call(op, args):
                if len(args) == 1:
                    func = getattr(self.xp, op)
                else:
                    func = getattr(self.xp, op)
                vals = [self._einsum_lower(arg, loops, kwargs) for arg in self.args]
                return func(*vals)
            case _:
                raise Exception(f"[Einsum Lower] Unrecognized node: {root}")  
    
    def _glam_lower(self, root):
        match root:
            case glm.GlamEinsum(op, tns, idxs, arg):
                loops = arg.get_idxs()
                assert set(idxs).issubset(loops)
                loops = sorted(loops)
                arg = self._einsum_lower(arg, loops, kwargs)
                axis = tuple(i for i in range(len(loops)) if loops[i] not in idxs)
                if op is not None:
                    op = getattr(self.xp, op)
                    val = op(arg, axis=axis)
                else:
                    assert set(idxs) == set(loops)
                    val = arg
                dropped = [idx for idx in loops if idx in idxs]
                axis = [dropped.index(idx) for idx in idxs]
                self.var_map[tns] = xp.transpose(val, axis)

            case glm.Produces(tns):
                return self.var_map[tns]

            case glm.GlamLoop(cond, bodies):
                loop_cond = self._einsum_lower(cond)
                assert(isinstance(loop_cond, bool))
                while loop_cond:
                    for body in bodies:
                        res = self._glam_lower(body)
                        if isinstance(body, glm.Produces):
                            return res

                    loop_cond = self._einsum_lower(cond)
                    assert(isinstance(loop_cond, bool))

            case glm.GlamBody(bodies):
                for body in bodies:
                    res = self._glam_lower(body)
                    if isinstance(body, glm.Produces):
                        return res
            
            case _:
                raise Exception(f"[Glam Lower] Unrecognized node: {root}")

    def __call__(self, prgm, kwargs):
        self.var_map = kwargs
        res = self._glam_lower(prgm)
        self.var_map.clear()
        return res