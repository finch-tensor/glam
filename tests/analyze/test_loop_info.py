from glam.frontend.lark.parser import GlamParser
from glam.ir.glam_nodes import Break, While
from glam.passes.core_analyze.loop_info import LoopAnalysisPass
from glam.passes.passes import PassContext


def _loop_info(source: str):
    function = GlamParser().parse_glam(source)
    context = PassContext()
    assert LoopAnalysisPass().run(function, context) is function
    return function, context.get_result(LoopAnalysisPass)


def test_loop_info_without_loops():
    _, loop_info = _loop_info(
        """
        function f(A)
            B[] = A[]
            return B
        end
        """
    )

    assert loop_info.loops == []
    assert all(loop_info.get_loop_depth(block) == 0 for block in loop_info.cfg.blocks.values())


def test_loop_info_finds_nested_loops():
    function, loop_info = _loop_info(
        """
        function f(A, N)
            while A[] < N[]
                A[] = A[] + 1
                while A[] < N[]
                    A[] = A[] + 2
                end
            end
            return A
        end
        """
    )

    outer_while = function.body.bodies[0]
    assert isinstance(outer_while, While)
    inner_while = outer_while.bodies[1]
    assert isinstance(inner_while, While)

    (outer,) = loop_info.top_level_loops
    (inner,) = outer.subloops
    assert len(loop_info.loops) == 2
    assert inner.parent is outer
    assert (outer.depth, inner.depth) == (1, 2)
    assert all(outer.contains(block) for block in inner.blocks)
    assert len(inner.blocks) < len(outer.blocks)

    # Each header holds its loop condition.
    assert outer.header.statements == [outer_while.cond]
    assert inner.header.statements == [inner_while.cond]
    assert loop_info.is_loop_header(outer.header)
    assert loop_info.is_loop_header(inner.header)

    assert loop_info.get_loop_for_stmt(outer_while.bodies[0]) is outer
    assert loop_info.get_loop_for_stmt(inner_while.bodies[0]) is inner
    assert loop_info.get_loop_for_stmt(function.body.bodies[1]) is None

    # The only way out of a while loop is through its header.
    assert outer.exiting_blocks == [outer.header]
    assert inner.exiting_blocks == [inner.header]
    assert len(outer.exit_blocks) == 1
    assert inner.exit_blocks[0] in outer.blocks
    assert outer.preheader is not None
    assert not outer.contains(outer.preheader)
    assert inner.preheader is not None
    assert inner.preheader in outer.blocks


def test_loop_info_tracks_break_and_continue():
    function, loop_info = _loop_info(
        """
        function f(A, B, N)
            while A[] < N[]
                if B[i] < A[i]
                    B[i] = A[i]
                    continue
                else
                    break
                end
            end
            return B
        end
        """
    )

    (loop,) = loop_info.loops
    # The continue block jumps back to the header, so it is a latch.
    assert loop.latches
    assert all(loop.header in latch.successors for latch in loop.latches)

    # The break block cannot reach a latch, so it lies outside the natural loop
    # and the if condition becomes an exiting block alongside the header.
    if_else = function.body.bodies[0].bodies[0]
    (break_block,) = [
        block
        for block in loop_info.cfg.blocks.values()
        if any(isinstance(statement, Break) for statement in block.statements)
    ]
    (condition_block,) = [
        block for block in loop.blocks if block.statements == [if_else.cond]
    ]
    assert not loop.contains(break_block)
    assert loop.exiting_blocks == [loop.header, condition_block]
    assert break_block in loop.exit_blocks
    assert len(loop.exit_blocks) == 2

    assert loop_info.get_loop_for_stmt(if_else.cond) is loop
    assert loop_info.get_loop_for(break_block) is None
