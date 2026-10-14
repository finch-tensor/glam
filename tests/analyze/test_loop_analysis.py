from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import Break, While
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.passes import GlamPassContext


def _loop_info(source: str):
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats)
    assert LoopAnalysisPass().run(function, context) is function
    return function, context.get_result(LoopAnalysisPass)


def test_loop_info_without_loops():
    _, loop_info = _loop_info(
        """
        function f(A)
            B[] = 0
            B[] = A[]
            return B
        end

        A = Tensor(Element(0))
        B = Tensor(Element(0))
        """
    )

    assert loop_info.loops == []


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

        A = Tensor(Element(0))
        N = Tensor(Element(0))
        """
    )

    outer_while = function.body.bodies[0]
    assert isinstance(outer_while, While)
    inner_while = outer_while.bodies[1]
    assert isinstance(inner_while, While)

    assert len(loop_info.loops) == 2
    outer = loop_info.get_loop_for_stmt(outer_while.bodies[0])
    inner = loop_info.get_loop_for_stmt(inner_while.bodies[0])
    assert outer is not inner
    assert all(outer.contains(block) for block in inner.blocks)
    assert len(inner.blocks) < len(outer.blocks)

    # Each header holds its loop condition.
    assert outer.header.statements == [outer_while.cond]
    assert inner.header.statements == [inner_while.cond]

    assert loop_info.get_loop_for_stmt(outer_while.cond) is outer
    assert loop_info.get_loop_for_stmt(inner_while.cond) is inner
    assert loop_info.get_loop_for_stmt(function.body.bodies[1]) is None


def test_loop_info_tracks_break_and_continue():
    function, loop_info = _loop_info(
        """
        function f(A, B, M, N)
            while M[] < N[]
                if B[i] < A[i]
                    B[i] = A[i]
                    continue
                else
                    break
                end
            end
            return B
        end

        A = Tensor(Dense(Element(0)))
        B = Tensor(Dense(Element(0)))
        M = Tensor(Element(0))
        N = Tensor(Element(0))
        """
    )

    (loop,) = loop_info.loops

    # The break block cannot reach the header again, so it lies outside the
    # natural loop.
    if_else = function.body.bodies[0].bodies[0]
    (break_block,) = [
        block
        for block in loop_info.cfg.blocks.values()
        if any(isinstance(statement, Break) for statement in block.statements)
    ]
    assert not loop.contains(break_block)
    assert all(loop_info.get_loop_for_stmt(s) is None for s in break_block.statements)

    assert loop_info.get_loop_for_stmt(if_else.cond) is loop
    assert loop_info.get_loop_for_stmt(if_else.if_bodies[0]) is loop
