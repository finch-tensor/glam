from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import Access, Alias, PointwiseCall, Einsum, Index, Literal
from glam.passes.cfg_builder import CoreCFGBuilder
from glam.passes.core_optimize.loop_ordering import (
    LOOP_ORDER,
    LoopOrderingPass,
    order_loops,
)
from glam.passes.passes import GlamPassContext

A, B, C = Alias("A"), Alias("B"), Alias("C")
i, j, k = Index("i"), Index("j"), Index("k")


def test_loops_follow_the_storage_order_of_reads():
    # C[i, j] += A[k, i] * B[k, j] reads A and B with k outermost.
    (matmul,) = order_loops(
        (
            Einsum(
                Literal(ffuncs.add),
                C,
                (i, j),
                PointwiseCall(
                    Literal(ffuncs.mul),
                    (Access(A, (k, i)), Access(B, (k, j))),
                ),
            ),
        )
    )
    order = matmul.get_metadata(LOOP_ORDER)
    assert set(order) == {i, j, k}
    assert order.index(k) < order.index(i)
    assert order.index(k) < order.index(j)


def test_transposed_write_keeps_the_read_concordant():
    (transpose,) = order_loops(
        (Einsum(Literal(ffuncs.overwrite), C, (i, j), Access(A, (j, i))),)
    )
    assert transpose.get_metadata(LOOP_ORDER) == (j, i)


def test_pass_annotates_every_einsum_of_kernel_blocks():
    function, formats = GlamParser().parse_glam(
        """
        function f(A, G)
            nA0 = size(A, 0)
            nG1 = size(G, 1)
            C = Tensor(nA0[])
            D = Tensor(nG1[])
            C[i] = A[i]
            D[j] min= C[i] + G[i, j]
            return D
        end

        A: Tensor(Dense(Element(0.0)))
        G: Tensor(Dense(Dense(Element(0.0))))
        C: Tensor(Dense(Element(0.0)))
        D: Tensor(Dense(Element(Inf)))
        nA0: Scalar(0)
        nG1: Scalar(0)
        """
    )
    context = GlamPassContext(function, formats)
    LoopOrderingPass().run(function, context)

    kernel_statements = [
        statement
        for block in context.cfg.blocks.values()
        if context.cfg.is_kernel_block(block)
        for statement in block.statements
    ]
    assert len(kernel_statements) == 2
    assert all(
        statement.get_metadata(LOOP_ORDER) is not None
        for statement in kernel_statements
    )
