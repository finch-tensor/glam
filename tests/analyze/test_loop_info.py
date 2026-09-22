import pytest

from glam.analyze import (
    Loop,
    LoopInfo,
    glam_build_cfg,
    glam_desugar,
    number_statements,
)
from glam.frontend.parser import parse_glam_function
from glam.nodes import NumberedStatement


def build_loop_info(fn):
    """Helper to build CFG and compute LoopInfo for a python function."""
    glam_fn = parse_glam_function(fn)
    numbered_prgm, _ = number_statements(glam_fn)
    desugared_prgm = glam_desugar(numbered_prgm)
    cfg = glam_build_cfg(desugared_prgm)
    return cfg, LoopInfo(cfg)


def single_loop_fn(n):
    t = 0
    while t < n:
        t = t + 1
    return t


def nested_loops_fn(n, m):
    i = 0
    while i < n:
        j = 0
        while j < m:
            j = j + 1
        i = i + 1
    return i


def sequential_loops_fn(n, m):
    i = 0
    while i < n:
        i = i + 1
    j = 0
    while j < m:
        j = j + 1
    return i + j


def straightline_fn(a, b):
    c = a + b
    return c


@pytest.fixture
def single_loop():
    return build_loop_info(single_loop_fn)


@pytest.fixture
def nested_loops():
    return build_loop_info(nested_loops_fn)


@pytest.fixture
def sequential_loops():
    return build_loop_info(sequential_loops_fn)


@pytest.fixture
def straightline():
    return build_loop_info(straightline_fn)


def test_straightline_has_no_loops(straightline):
    """Test that straightline code without loops discovers 0 loops."""
    cfg, loop_info = straightline
    assert len(loop_info.loops) == 0
    for block in cfg.blocks.values():
        assert not loop_info.is_in_loop(block)
        assert loop_info.get_loop_for(block) is None
        assert loop_info.get_loop_depth(block) == 0


def test_single_loop_detection(single_loop):
    """Test that a single while loop is correctly identified."""
    cfg, loop_info = single_loop
    assert len(loop_info.loops) == 1
    loop = loop_info.loops[0]

    # Verify loop properties
    assert loop.parent is None
    assert len(loop.sub_loops) == 0
    assert len(loop.blocks) >= 1

    # Header block
    header = loop.header
    assert loop.is_loop_header(header)
    assert loop.contains(header)
    assert loop_info.is_in_loop(header)
    assert loop_info.get_loop_depth(header) == 1

    # Non-loop blocks (like entry/exit)
    assert loop_info.get_loop_for(cfg.entry_block) is None
    assert loop_info.get_loop_depth(cfg.entry_block) == 0


def test_while_header_contains_only_the_condition(single_loop):
    """Loop tests live in a dedicated header, not the preceding/body block."""

    _, loop_info = single_loop
    header = loop_info.loops[0].header

    assert len(header.statements) == 1
    assert not isinstance(header.statements[0], NumberedStatement)
    assert len(header.successors) == 2


def test_nested_loops_hierarchy(nested_loops):
    """Test detection of outer and inner loops with parent/child relationships and depths."""
    cfg, loop_info = nested_loops

    # Top-level loops list should have 1 outer loop
    assert len(loop_info.loops) == 1
    outer_loop = loop_info.loops[0]

    # Outer loop should have 1 sub-loop (inner loop)
    assert len(outer_loop.sub_loops) == 1
    inner_loop = outer_loop.sub_loops[0]

    # Verify parent relationship
    assert inner_loop.parent == outer_loop
    assert outer_loop.parent is None

    # Inner loop blocks should be a subset of outer loop blocks
    assert inner_loop.blocks.issubset(outer_loop.blocks)

    # Check loop depths
    inner_header = inner_loop.header
    outer_header = outer_loop.header

    assert loop_info.get_loop_depth(inner_header) == 2
    assert loop_info.get_loop_depth(outer_header) == 1
    assert loop_info.get_loop_for(inner_header) == inner_loop


def test_sequential_loops(sequential_loops):
    """Test that two separate sequential while loops are detected as distinct top-level loops."""
    cfg, loop_info = sequential_loops

    # Should have 2 top-level loops
    assert len(loop_info.loops) == 2
    loop1, loop2 = loop_info.loops

    # Both are top-level
    assert loop1.parent is None
    assert loop2.parent is None

    # The two loops have distinct non-overlapping headers
    assert loop1.header != loop2.header
    assert loop1.blocks.isdisjoint(loop2.blocks)


@pytest.mark.parametrize("block_id_query", ["ENTRY_0", "EXIT_1"])
def test_entry_exit_not_in_loop(single_loop, block_id_query):
    """Test that CFG entry and exit blocks are never part of any loop."""
    cfg, loop_info = single_loop
    assert not loop_info.is_in_loop(block_id_query)
    assert loop_info.get_loop_depth(block_id_query) == 0
