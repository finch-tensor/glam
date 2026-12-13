from glam.passes.cfg_builder import CoreCFGBuilder
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Alias,
    Body,
    Break,
    PointwiseCall,
    Einsum,
    FixpointLoop,
    Function,
    Return,
    FunctionCall,
)


def test_cfg_builder_models_control_flow():
    function, formats = GlamParser().parse_glam(
        """
        function relax(A, B, M, N)
            while (M[] < N[])
                if (B[i] < A[i])
                    B[i] = A[i]
                else
                    break
                end
            end
            return B
        end

        A: Tensor(Dense(Element(0.0)))
        B: Tensor(Dense(Element(0.0)))
        M: Scalar(0)
        N: Scalar(0)
        """
    )

    cfg = CoreCFGBuilder.build(function)

    assert len(cfg.entry_block.successors) == 1
    assert cfg.exit_block.predecessors

    break_block = next(
        block
        for block in cfg.blocks.values()
        if any(isinstance(statement, Break) for statement in block.statements)
    )
    return_block = next(
        block
        for block in cfg.blocks.values()
        if any(isinstance(statement, Return) for statement in block.statements)
    )

    assert break_block.successors
    assert return_block.successors[0] in cfg.exit_block.predecessors

    condition_blocks = [
        block
        for block in cfg.blocks.values()
        if any(isinstance(statement, PointwiseCall) for statement in block.statements)
    ]
    assert condition_blocks
    assert all(len(block.statements) == 1 for block in condition_blocks)


def test_cfg_builder_isolates_initializations_but_not_index_assignments():
    function, formats = GlamParser().parse_glam(
        """
        function f(A)
            nA0 = size(A, 0)
            before = Tensor(nA0)
            before[i] = A[i]
            after = Tensor(nA0)
            after[0] = 1.0
            after[i] = before[i] + after[i]
            return after
        end

        A: Tensor(Dense(Element(0.0)))
        before: Tensor(Dense(Element(0.0)))
        after: Tensor(Dense(Element(0.0)))
        nA0: Scalar(0)
        """
    )

    cfg = CoreCFGBuilder.build(function)
    isolated = [
        block
        for block in cfg.blocks.values()
        if any(
            isinstance(statement, FunctionCall) and statement.is_allocation
            for statement in block.statements
        )
    ]

    assert len(isolated) == 2
    for block in isolated:
        assert len(block.statements) == 1
        assert block.predecessors
        assert block.successors
        assert not cfg.is_kernel_block(block)

    # The store joins the Einsum after it in one kernel block.
    (assign_block,) = [
        block
        for block in cfg.blocks.values()
        if any(
            isinstance(statement, Einsum) and statement.is_store
            for statement in block.statements
        )
    ]
    assert [
        (type(statement), statement.is_store) for statement in assign_block.statements
    ] == [(Einsum, True), (Einsum, False)]
    assert cfg.is_kernel_block(assign_block)


def _kernel_blocks(function):
    """The statements of each kernel block of function, in reverse postorder."""
    cfg = CoreCFGBuilder.build(function)
    return [
        block.statements
        for block in cfg.reverse_postorder()
        if cfg.is_kernel_block(block)
    ]


def test_einsums_of_a_basic_block_form_one_kernel_block():
    function, formats = GlamParser().parse_glam(
        """
        function f(A, G)
            nA0 = size(A, 0)
            nG1 = size(G, 1)
            C = Tensor(nA0)
            D = Tensor(nG1)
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

    _, _, _, _, define_c, define_d, _ = function.body.bodies
    assert _kernel_blocks(function) == [[define_c, define_d]]


def test_initializations_are_not_in_kernel_blocks():
    function, formats = GlamParser().parse_glam(
        """
        function f(A)
            nA0 = size(A, 0)
            result = Tensor(nA0)
            result[i] = A[i]
            return result
        end

        A: Tensor(Dense(Element(0.0)))
        result: Tensor(Dense(Element(0.0)))
        nA0: Scalar(0)
        """
    )

    _, _, result, _ = function.body.bodies
    assert _kernel_blocks(function) == [[result]]


def test_control_flow_splits_kernel_blocks():
    function, formats = GlamParser().parse_glam(
        """
        function f(n, flag)
            t[] = 0
            while (flag[])
                if (flag[])
                    t[] = t[] + 1
                else
                    break
                end
            end
            return t
        end

        n: Scalar(0)
        flag: Scalar(false)
        t: Scalar(0)
        """
    )

    init, loop, _ = function.body.bodies
    (branch,) = loop.bodies
    (increment,) = branch.if_bodies
    assert _kernel_blocks(function) == [[init], [increment]]


def test_rebuilding_the_program_from_its_cfg_gives_the_program():
    function, formats = GlamParser().parse_glam(
        """
        function f(n, flag)
            t[] = 0
            while (flag[])
                if (flag[])
                    t[] = t[] + 1
                else
                    if (flag[])
                        return t
                    end
                    break
                end
            end
            values = Tensor(n)
            values[0] = 1
            return t
        end

        n: Scalar(0)
        flag: Scalar(false)
        t: Scalar(0)
        values: Tensor(Dense(Element(0)))
        """
    )

    cfg = CoreCFGBuilder.build(function)
    rebuilt = Function(cfg.name, cfg.args, Body(cfg.rebuild()))

    assert rebuilt == function


TRANSPOSE_FORMATS = """
G: Tensor(Dense(SparseList(Element(0.0))))
G_T: Tensor(Dense(SparseList(Element(0.0))))
H: Tensor(Dense(SparseList(Element(1.0))))
"""


def test_custom_constructors_are_in_blocks_of_their_own():
    function, _ = GlamParser().parse_glam(
        """
        function f(G, H)
            G_T = transpose(G)
            H[i, j] = G_T[i, j] * 2.0
            return H
        end
        """
        + TRANSPOSE_FORMATS
    )
    transpose, scale, _ = function.body.bodies

    cfg = CoreCFGBuilder.build(function)
    (transpose_block,) = [
        block for block in cfg.blocks.values() if transpose in block.statements
    ]
    assert transpose_block.statements == [transpose]
    assert not cfg.is_kernel_block(transpose_block)
    assert _kernel_blocks(function) == [[scale]]


def test_copies_are_in_kernel_blocks():
    function, _ = GlamParser().parse_glam(
        """
        function f(G, G_T, H, D, D_T)
            G_T[i, j] = G[j, i]
            H[i, j] = G[j, i]
            D_T[i, j] = D[j, i]
            return G_T
        end
        D: Tensor(Dense(Dense(Element(0.0))))
        D_T: Tensor(Dense(Dense(Element(0.0))))
        """
        + TRANSPOSE_FORMATS
    )
    transpose, between_formats, dense, _ = function.body.bodies

    # Only custom constructors are computed outside of kernels, so copies are
    # compiled to kernels whatever their formats.
    assert _kernel_blocks(function) == [[transpose, between_formats, dense]]


def test_cfg_builder_rebuilds_fixpoint_loops():
    function, _ = GlamParser().parse_glam(
        """
        function f(A, B, N)
            fixpoint(B)
                B[i] min= A[i]
                if (N[] > 0)
                    break
                end
            end
            return B
        end

        A: Tensor(Dense(Element(0.0)))
        B: Tensor(Dense(Element(0.0)))
        N: Scalar(0)
        """
    )

    cfg = CoreCFGBuilder.build(function)

    # The header holds the loop without its bodies.
    (header,) = [
        block
        for block in cfg.blocks.values()
        if any(isinstance(statement, FixpointLoop) for statement in block.statements)
    ]
    assert header.statements == [FixpointLoop((Alias("B"),), ())]
    assert cfg.rebuild() == function.body.bodies
