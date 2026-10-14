from glam.passes.cfg_builder import CoreCFGBuilder
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Body,
    Break,
    Call,
    Continue,
    Einsum,
    Function,
    IndexAssign,
    Initialize,
    Return,
)


def test_cfg_builder_models_control_flow():
    function, _ = GlamParser().parse_glam(
        """
        function relax(A, B, M, N)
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

        A = Tensor(Dense(Element(0.0)))
        B = Tensor(Dense(Element(0.0)))
        M = Tensor(Element(0))
        N = Tensor(Element(0))
        """
    )

    cfg = CoreCFGBuilder.build(function)

    assert len(cfg.entry_block.successors) == 1
    assert cfg.exit_block.predecessors

    continue_block = next(
        block
        for block in cfg.blocks.values()
        if any(isinstance(statement, Continue) for statement in block.statements)
    )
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

    assert continue_block.successors
    assert break_block.successors
    assert continue_block.successors != break_block.successors
    assert return_block.successors[0] in cfg.exit_block.predecessors

    condition_blocks = [
        block
        for block in cfg.blocks.values()
        if any(isinstance(statement, Call) for statement in block.statements)
    ]
    assert condition_blocks
    assert all(len(block.statements) == 1 for block in condition_blocks)


def test_cfg_builder_isolates_initializations_but_not_index_assignments():
    function, _ = GlamParser().parse_glam(
        """
        function f(A)
            before = Tensor(size(A, 0))
            before[i] = A[i]
            after = Tensor(size(A, 0))
            after[0] = 1.0
            after[i] = before[i] + after[i]
            return after
        end

        A = Tensor(Dense(Element(0.0)))
        before = Tensor(Dense(Element(0.0)))
        after = Tensor(Dense(Element(0.0)))
        """
    )

    cfg = CoreCFGBuilder.build(function)
    isolated = [
        block
        for block in cfg.blocks.values()
        if any(isinstance(statement, Initialize) for statement in block.statements)
    ]

    assert len(isolated) == 2
    for block in isolated:
        assert len(block.statements) == 1
        assert block.predecessors
        assert block.successors
        assert not CoreCFGBuilder.is_kernel_block(block)

    # The index assignment joins the Einsum after it in one kernel block.
    (assign_block,) = [
        block
        for block in cfg.blocks.values()
        if any(isinstance(statement, IndexAssign) for statement in block.statements)
    ]
    assert [type(statement) for statement in assign_block.statements] == [
        IndexAssign,
        Einsum,
    ]
    assert CoreCFGBuilder.is_kernel_block(assign_block)


def _kernel_blocks(function):
    """The statements of each kernel block of function, in reverse postorder."""
    return [
        block.statements
        for block in CoreCFGBuilder.build(function).reverse_postorder()
        if CoreCFGBuilder.is_kernel_block(block)
    ]


def test_einsums_of_a_basic_block_form_one_kernel_block():
    function, _ = GlamParser().parse_glam(
        """
        function f(A, G)
            C = Tensor(size(A, 0))
            D = Tensor(size(G, 1))
            C[i] = A[i]
            D[j] min= C[i] + G[i, j]
            return D
        end

        A = Tensor(Dense(Element(0.0)))
        G = Tensor(Dense(Dense(Element(0.0))))
        C = Tensor(Dense(Element(0.0)))
        D = Tensor(Dense(Element(Inf)))
        """
    )

    _, _, define_c, define_d, _ = function.body.bodies
    assert _kernel_blocks(function) == [[define_c, define_d]]


def test_initializations_are_not_in_kernel_blocks():
    function, _ = GlamParser().parse_glam(
        """
        function f(A)
            result = Tensor(size(A, 0))
            result[i] = A[i]
            return result
        end

        A = Tensor(Dense(Element(0.0)))
        result = Tensor(Dense(Element(0.0)))
        """
    )

    _, result, _ = function.body.bodies
    assert _kernel_blocks(function) == [[result]]


def test_control_flow_splits_kernel_blocks():
    function, _ = GlamParser().parse_glam(
        """
        function f(n, flag)
            t[] = 0
            while flag[]
                if flag[]
                    t[] = t[] + 1
                    continue
                else
                    break
                end
            end
            return t
        end

        n = Tensor(Element(0))
        flag = Tensor(Element(false))
        t = Tensor(Element(0))
        """
    )

    init, loop, _ = function.body.bodies
    (branch,) = loop.bodies
    increment, _ = branch.if_bodies
    assert _kernel_blocks(function) == [[init], [increment]]


def test_rebuilding_the_program_from_its_cfg_gives_the_program():
    function, _ = GlamParser().parse_glam(
        """
        function f(n, flag)
            t[] = 0
            while flag[]
                if flag[]
                    t[] = t[] + 1
                    continue
                else
                    if flag[]
                        return t
                    end
                    break
                end
            end
            values = Tensor(n[])
            values[0] = 1
            return t
        end

        n = Tensor(Element(0))
        flag = Tensor(Element(false))
        t = Tensor(Element(0))
        values = Tensor(Dense(Element(0)))
        """
    )

    cfg = CoreCFGBuilder.build(function)
    rebuilt = Function(cfg.name, cfg.args, Body(cfg.rebuild()))

    assert rebuilt == function
