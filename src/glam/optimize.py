from . import nodes as glm


def optimize(prgm: glm.GlamNode) -> glm.GlamNode:
    prgm = apply_active_set(prgm)
    prgm = apply_early_stop(prgm)
    return prgm


def apply_active_set(root: glm.GlamNode):
    def rule_0(node):
        return node
        # match node:
        #     case glm.GlamEinsum() as ein:
        #         if ein.arg is glm.Call and ein.tns.name in [v.tns.name for v in ein.arg.args]:
        #             return [

        #             ]
        #         return node

    # return Rewrite(PostWalk(rule_0))(root)
    return root

def apply_early_stop(root: glm.GlamNode):
    return root
