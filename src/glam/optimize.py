from . import nodes as glm
from finchlite.symbolic import PostWalk, Rewrite

def optimize(prgm: glm.GlamNode) -> glm.GlamNode:
    prgm = insert_double_buffers(prgm)
    prgm = early_loop_breaks(prgm)
    return prgm

def insert_double_buffers(root: glm.GlamNode):
    """
        Within the GlamLoop body, any in-place updates need to be
        double buffered. This is not an optimization but it provides two
        benefits
            1. Finch Notation expects double buffering
            2. It provides access to the result from the previous and
                current iteration which is needed for other optimizations.
    """
    def rule_0(node):
        return node
        # match node:
        #     case glm.GlamEinsum() as ein:
        #         if ein.arg is glm.Call and ein.tns.name in [v.tns.name for v in ein.arg.args]:
        #             return [

        #             ]
        #         return node
    return Rewrite(PostWalk(rule_0))(root)

def early_loop_breaks(root: glm.GlamNode):
    return root