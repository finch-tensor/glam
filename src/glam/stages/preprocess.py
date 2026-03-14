from ..frontend.nodes import Body, Loop, Einsum, EinsumBasicBlock
from ..symbolic.rewriters import Rewrite, PostWalk


def group_einsum_basic_blocks(root):
    """
    A rewriter which groups consecutive Einsum statements into EinsumBasicBlocks.
    """

    def rule_0(node):
        match node:
            case Body(bodies):
                rw_bodies = []
                basic_block = []
                for stmt in bodies:
                    if isinstance(stmt, Einsum):
                        basic_block.append(stmt)
                    else:
                        if len(basic_block) > 0:
                            rw_bodies.append(EinsumBasicBlock(tuple(basic_block)))
                            basic_block = []
                        rw_bodies.append(stmt)

                if len(basic_block) > 0:
                    rw_bodies.append(EinsumBasicBlock(tuple(basic_block)))

                return Body(tuple(rw_bodies))

            case Loop(cond, bodies):
                rw_bodies = []
                basic_block = []
                for stmt in bodies:
                    if isinstance(stmt, Einsum):
                        basic_block.append(stmt)
                    else:
                        if len(basic_block) > 0:
                            rw_bodies.append(EinsumBasicBlock(tuple(basic_block)))
                            basic_block = []
                        rw_bodies.append(stmt)

                if len(basic_block) > 0:
                    rw_bodies.append(EinsumBasicBlock(tuple(basic_block)))

                return Loop(cond, tuple(rw_bodies))

    result = Rewrite(PostWalk(rule_0))(root)
    return result
