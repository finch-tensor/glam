from .. import nodes as glm


def _expr_lower(root, loops):
    match root:
        case glm.Literal(value):
            return str(value)
        case glm.Access(tns, idxs):
            if len(idxs) == 0:
                return tns.name
            exp_idxs = [i for i in range(len(loops)) if loops[i] not in idxs]
            return f"xp.expand_dims({tns.name}, {exp_idxs})"
        case glm.Call(op, args):
            args_str = ",".join([_expr_lower(arg, loops) for arg in args])
            return f"xp.{op.val}({args_str})"
        case _:
            raise Exception(f"[GlamLower.EinsumLower] Unrecognized node: {root}")


def glam_lower(root):
    match root:
        case glm.GlamBody(bodies):
            prgm = ""
            for body in bodies:
                prgm += f"{glam_lower(body)}\n"
            return prgm.rstrip("\n")

        case glm.GlamLoop(cond, bodies):
            loop_prgm = f"while {_expr_lower(cond, [])}:\n"
            for body in bodies:
                loop_prgm += f"{glam_lower(body)}\n"
            return loop_prgm.rstrip("\n")

        case glm.Produces(args):
            ret_list = ",".join([tns.name for tns in args])
            return f"return {ret_list}"

        case glm.GlamEinsum(op, tns, idxs, arg):
            loops = sorted(arg.get_idxs())
            assert set(idxs).issubset(loops)
            einsum_res = _expr_lower(arg, loops)
            if op.val != "overwrite":
                axis = tuple(i for i in range(len(loops)) if loops[i] not in idxs)
                einsum_res = f"xp.{op.val}({einsum_res}, axis={str(axis)})"

            einsum_prgm = ""
            if len(loops) > 0:
                einsum_prgm += f"{tns.name} = xp.lazy({tns.name})\n"
                einsum_prgm += f"{tns.name} = xp.compute({einsum_res})"
            else:
                einsum_prgm += f"{tns.name} = {einsum_res}"

            return einsum_prgm

        case _:
            raise Exception(f"[GlamLower] Unrecognized node: {root}")
