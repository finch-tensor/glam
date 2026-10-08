from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_optimize.utils import rewrite_kernel_blocks
from glam.passes.passes import PassContext


def test_rewrite_kernel_blocks_splices_the_rewritten_statements():
    program = GlamParser().parse_glam(
        """
        function f(A, flag)
            B[i] = A[i]
            C[i] = B[i]
            while flag[]
                C[i] = C[i] + 1
            end
            return C
        end
        """
    )
    _, second, loop, return_ = program.body.bodies
    seen = []

    def keep_last(statements, live_out):
        seen.append(live_out)
        return statements[-1:]

    rewritten = rewrite_kernel_blocks(program, PassContext(program), keep_last)

    assert rewritten.body.bodies[0] is second
    assert rewritten.body.bodies[1].bodies == loop.bodies
    assert rewritten.body.bodies[2] is return_
    # Each block is rewritten with the aliases live at its end.
    assert seen == [{glm.Alias("C"), glm.Alias("flag")}] * 2
