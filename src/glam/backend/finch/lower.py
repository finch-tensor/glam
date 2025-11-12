import glam.nodes as glm
import numpy as np
import finch


class FinchBackend:
    def __init__(self):
        self.xp = finch
        self.var_map = {}

    def _einsum_lower(self, root, loops):
        match root:
            case glm.Literal(value):
                # Create a scalar array with the same shape as needed
                # shape = [1] * len(loops)
                # return self.xp.full(shape, value)
                return finch.asarray(np.asarray(value))
            case glm.Access(tns, idxs):
                assert len(idxs) == len(set(idxs))
                perm = [idxs.index(idx) for idx in loops if idx in idxs]
                tns_access = self.var_map[tns.name]
                tns_access = self.xp.permute_dims(tns_access, perm)
                return self.xp.expand_dims(
                    tns_access, [i for i in range(len(loops)) if loops[i] not in idxs]
                )
            case glm.Call(op, args):
                func = getattr(self.xp, op.val)
                vals = [self._einsum_lower(arg, loops) for arg in args]
                # TODO: add checks for operations for example, less than comparisons need to happen on 2 scalars
                return func(*vals)
            case _:
                raise Exception(f"[Einsum Lower] Unrecognized node: {root}")

    def _glam_lower(self, root):
        match root:
            case glm.GlamEinsum(op, tns, idxs, arg):
                loops = arg.get_idxs()
                assert set(idxs).issubset(loops)
                loops = sorted(loops)
                arg = self._einsum_lower(arg, loops)
                axis = tuple(i for i in range(len(loops)) if loops[i] not in idxs)
                if op.val != "overwrite":
                    xp_func = getattr(self.xp, op.val)
                    val = xp_func(arg, axis=axis)
                else:
                    assert set(idxs) == set(loops)
                    val = arg
                dropped = [idx for idx in loops if idx in idxs]
                axis = [dropped.index(idx) for idx in idxs]
                self.var_map[tns.name] = self.xp.permute_dims(val, axis)

            case glm.Produces(tns):
                return self.var_map[tns.name]

            case glm.GlamLoop(cond, bodies):
                loop_cond = self._einsum_lower(cond, cond.get_idxs()).__bool__()
                assert isinstance(loop_cond, bool)
                while loop_cond:
                    for body in bodies:
                        res = self._glam_lower(body)
                        if isinstance(body, glm.Produces):
                            return res

                    loop_cond = self._einsum_lower(cond, cond.get_idxs()).__bool__()
                    assert isinstance(loop_cond, bool)

            case glm.GlamBody(bodies):
                for body in bodies:
                    res = self._glam_lower(body)
                    if isinstance(body, glm.Produces):
                        return res

            case _:
                raise Exception(f"[Glam Lower] Unrecognized node: {root}")

    def __call__(self, prgm, **kwargs):
        self.var_map = kwargs
        res = self._glam_lower(prgm)
        self.var_map.clear()
        return res
