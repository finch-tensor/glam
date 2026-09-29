from glam.analyze.cfg_builder import glam_build_cfg
from glam.frontend.ir.parser import GlamParser
from glam.nodes import Break, Call, Continue, Return


def test_cfg_builder_models_control_flow():
    function = GlamParser().parse_glam(
        """
        function relax(A, B, N)
            while A[] < N[]
                for i in N[]
                    if B[i] < A[i]
                        B[i] = A[i]
                        continue
                    else
                        break
                    end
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
