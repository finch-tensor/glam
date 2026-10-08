from glam.passes.cfg_builder import glam_build_cfg, is_kernel_block
from glam.frontend.lark.parser import GlamParser, glam_operations
from glam.ir.core_nodes import (
    Body,
    Break,
    Call,
    Continue,
    Einsum,
    Function,
    IfElse,
    Return,
    While,
)


def test_cfg_builder_models_control_flow():
    function = GlamParser().parse_glam(
        """
        function relax(A, B, N)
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

    cfg = glam_build_cfg(function)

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


def test_cfg_builder_isolates_eager_only_einsums():
    function = GlamParser().parse_glam(
        """
        function f(A, n)
            before[i] = A[i]
            indices[i] = arange(n[])
            after[i] = before[i] + indices[i]
            return after
        end
        """
    )

    cfg = glam_build_cfg(function)
    eager_block = next(
        block
        for block in cfg.blocks.values()
        if len(block.statements) == 1
        and isinstance(block.statements[0], Einsum)
        and isinstance(block.statements[0].arg, Call)
        and block.statements[0].arg.op.val is glam_operations["arange"]
    )

    assert eager_block.predecessors
    assert eager_block.successors
    assert all(
        not any(
            isinstance(statement, Einsum)
            and isinstance(statement.arg, Call)
            and statement.arg.op.val is glam_operations["arange"]
            for statement in block.statements
        )
        for block in (*eager_block.predecessors, *eager_block.successors)
    )


def _kernel_blocks(function):
    """The statements of each kernel block of function, in program order."""
    return [
        block.statements
        for block in glam_build_cfg(function).program_order()
        if is_kernel_block(block)
    ]


def test_einsums_of_a_basic_block_form_one_kernel_block():
    function = GlamParser().parse_glam(
        """
        function f(A, G)
            C[i] = A[i]
            D[j] min= C[i] + G[i, j]
            return D
        end
        """
    )

    define_c, define_d, _ = function.body.bodies
    assert _kernel_blocks(function) == [[define_c, define_d]]


def test_eager_einsums_are_not_in_kernel_blocks():
    function = GlamParser().parse_glam(
        """
        function f(A, n)
            values[i] = arange(n[])
            result[i] = values[i] + A[i]
            return result
        end
        """
    )

    _, result, _ = function.body.bodies
    assert _kernel_blocks(function) == [[result]]


def test_control_flow_splits_kernel_blocks():
    function = GlamParser().parse_glam(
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
        """
    )

    init, loop, _ = function.body.bodies
    (branch,) = loop.bodies
    increment, _ = branch.if_bodies
    assert _kernel_blocks(function) == [[init], [increment]]


def test_rebuilding_the_program_from_its_cfg_gives_the_program():
    function = GlamParser().parse_glam(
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
            values[i] = arange(n[])
            return t
        end
        """
    )

    cfg = glam_build_cfg(function)
    rebuilt = Function(cfg.name, cfg.args, Body(cfg.rebuild(While, IfElse)))

    assert rebuilt == function
