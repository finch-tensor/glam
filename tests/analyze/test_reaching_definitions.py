import pytest

from glam.analyze import (
    Definition,
    ReachingDefinitionsAnalysis,
    glam_build_cfg,
    glam_desugar,
    number_statements,
)
from glam.frontend.parser import parse_glam_function
from glam.nodes import Variable


def build_analyzed_cfg(fn):
    """Helper to build CFG and run reaching definitions analysis on a python function."""
    glam_fn = parse_glam_function(fn)
    numbered_prgm, _ = number_statements(glam_fn)
    desugared_prgm = glam_desugar(numbered_prgm)
    cfg = glam_build_cfg(desugared_prgm)
    rd = ReachingDefinitionsAnalysis(cfg)
    rd.analyze()
    return cfg, rd


def func_straightline(a, b):
    x = 1
    y = 2
    x = 3
    z = x + y
    return z


def func_branching(a, cond):
    if cond:
        x = 10
    else:
        x = 20
    y = x + 1
    return y


def func_loop(n):
    x = 0
    t = 0
    while t < n:
        x = x + 10
        t = t + 1
    return x


@pytest.fixture
def straightline_analysis():
    return build_analyzed_cfg(func_straightline)


@pytest.fixture
def branching_analysis():
    return build_analyzed_cfg(func_branching)


@pytest.fixture
def loop_analysis():
    return build_analyzed_cfg(func_loop)


def test_straightline_kill_and_gen(straightline_analysis):
    """Test that later assignments kill previous definitions of the same variable."""
    cfg, rd = straightline_analysis
    var_x = Variable("x")
    var_y = Variable("y")

    # Find the main execution block
    exec_block = None
    for block in cfg.blocks.values():
        if "func_straightline" in block.id:
            exec_block = block
            break

    assert exec_block is not None
    out_state = rd.output_states[exec_block.id]

    assert var_x in out_state
    x_defs = out_state[var_x]
    assert len(x_defs) == 1
    x_def = next(iter(x_defs))
    assert x_def.var.name == "x"
    assert x_def.block_id == exec_block.id

    assert var_y in out_state
    y_defs = out_state[var_y]
    assert len(y_defs) == 1
    y_def = next(iter(y_defs))
    assert y_def.var.name == "y"
    assert y_def.block_id == exec_block.id


def test_branching_join_union(branching_analysis):
    """Test that after an if-else block, reaching definitions are the union of both branches."""
    cfg, rd = branching_analysis
    var_x = Variable("x")

    # Exit block or after-if block should see 2 reaching definitions of x
    exit_block = cfg.exit_block
    found_joined_block = False
    for block in cfg.blocks.values():
        in_state = rd.input_states.get(block.id, {})
        if var_x in in_state and len(in_state[var_x]) == 2:
            found_joined_block = True
            defs = in_state[var_x]
            block_ids = {d.block_id for d in defs}
            # The two definitions should originate from different blocks (then and else blocks)
            assert len(block_ids) == 2

    assert found_joined_block, "Expected to find a merge block with 2 reaching definitions of x"


def test_loop_backedge_reaching_definitions(loop_analysis):
    """Test that loop header has reaching definitions from both pre-loop and loop back-edge."""
    cfg, rd = loop_analysis
    var_x = Variable("x")
    var_t = Variable("t")

    found_loop_header = False
    for block in cfg.blocks.values():
        in_state = rd.input_states.get(block.id, {})
        # Loop header receives definitions from outside and inside the loop
        if var_x in in_state and len(in_state[var_x]) == 2:
            x_defs = in_state[var_x]
            sids = {d.sid for d in x_defs}
            assert len(sids) == 2
            found_loop_header = True

    assert found_loop_header, "Expected loop header to have reaching definitions from entry and back-edge"


@pytest.mark.parametrize("var_name", ["a", "b"])
def test_parameter_definitions_present(straightline_analysis, var_name):
    """Test that function parameters have initial reaching definitions."""
    cfg, rd = straightline_analysis
    param_var = Variable(var_name)

    found_param = False
    for block in cfg.blocks.values():
        out_state = rd.output_states.get(block.id, {})
        if param_var in out_state:
            found_param = True
            defs = out_state[param_var]
            assert len(defs) >= 1
            for d in defs:
                assert d.var.name == var_name

    assert found_param
