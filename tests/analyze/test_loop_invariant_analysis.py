import math
import numpy as np
import pytest

from glam.analyze import (
    LoopInvariantAnalysis,
    glam_build_cfg,
    glam_desugar,
    number_statements,
)
from glam.frontend.parser import parse_glam_function
from glam.nodes import NumberedStatement, Variable


def build_loop_invariant_analysis(fn):
    """Helper to build CFG and run LoopInvariantAnalysis on a python function."""
    glam_fn = parse_glam_function(fn)
    numbered_prgm, _ = number_statements(glam_fn)
    desugared_prgm = glam_desugar(numbered_prgm)
    cfg = glam_build_cfg(desugared_prgm)
    analysis = LoopInvariantAnalysis(cfg)
    return cfg, analysis, numbered_prgm


def bellman_ford_fn(G, n, xp, source=0):
    D = xp.full(n, math.inf)
    D[source] = 0.0
    t = 0
    while t < n:
        D = xp.min(xp.expand_dims(D, 1) + G, axis=0)
        t = t + 1
    return D


def loop_with_invariants_fn(G, n, xp):
    D = xp.full(n, math.inf)
    t = 0
    while t < n:
        W = G * 2
        K = W + 10
        D = xp.minimum(D, K)
        t = t + 1
    return D


def loop_all_variant_fn(n):
    t = 0
    s = 0
    while t < n:
        s = s + t
        t = t + 1
    return s


@pytest.fixture
def bf_analysis():
    return build_loop_invariant_analysis(bellman_ford_fn)


@pytest.fixture
def invar_analysis():
    return build_loop_invariant_analysis(loop_with_invariants_fn)


@pytest.fixture
def all_variant_analysis():
    return build_loop_invariant_analysis(loop_all_variant_fn)


def test_bellman_ford_invariance(bf_analysis):
    """
    In Bellman-Ford:
    - G, n, source, xp are defined outside the loop -> loop invariant
    - D, t are modified in the loop -> loop variant
    - Statement D = xp.min(...) is NOT loop invariant (depends on variant D)
    """
    cfg, analysis, _ = bf_analysis

    # Find the loop block
    loop_block = next(
        (
            block
            for block in cfg.blocks.values()
            if analysis.loop_info.is_in_loop(block)
            and any(isinstance(stmt, NumberedStatement) for stmt in block.statements)
        ),
        None,
    )

    assert loop_block is not None

    # Check invariant variables entering loop block
    invar_var_names = {v.name for v in analysis.invariant_vars[loop_block.id]}
    variant_var_names = {v.name for v in analysis.variant_vars[loop_block.id]}

    assert "G" in invar_var_names
    assert "n" in invar_var_names
    assert "source" in invar_var_names
    assert "xp" in invar_var_names

    assert "D" in variant_var_names
    assert "t" in variant_var_names

    # No assignment in the loop body is fully invariant
    assert len(analysis.invariant_stmts) == 0


def test_iterative_loop_invariant_discovery(invar_analysis):
    """
    Test multi-step iterative invariant discovery:
    - Step 1: W = G * 2 is marked invariant (G is outside def, 2 is literal)
    - Step 2: K = W + 10 is marked invariant (W was marked invariant in step 1, 10 is literal)
    - D = xp.minimum(D, K) remains variant (depends on variant D)
    - t = t + 1 remains variant (depends on variant t)
    """
    cfg, analysis, _ = invar_analysis

    loop_block = next(
        (
            block
            for block in cfg.blocks.values()
            if analysis.loop_info.is_in_loop(block)
            and any(isinstance(stmt, NumberedStatement) for stmt in block.statements)
        ),
        None,
    )

    assert loop_block is not None

    # Find statement IDs of W = G * 2 and K = W + 10
    sid_w = None
    sid_k = None
    sid_d = None
    sid_t = None

    for stmt in loop_block.statements:
        if isinstance(stmt, NumberedStatement):
            stmt_str = str(stmt.stmt)
            if "W =" in stmt_str:
                sid_w = stmt.sid
            elif "K =" in stmt_str:
                sid_k = stmt.sid
            elif "D =" in stmt_str:
                sid_d = stmt.sid
            elif "t =" in stmt_str:
                sid_t = stmt.sid

    assert sid_w is not None
    assert sid_k is not None
    assert sid_d is not None
    assert sid_t is not None

    # Invariants discovered
    assert analysis.is_statement_invariant(sid_w)
    assert analysis.is_statement_invariant(sid_k)

    # Variant statements
    assert not analysis.is_statement_invariant(sid_d)
    assert not analysis.is_statement_invariant(sid_t)


def test_loop_all_variant(all_variant_analysis):
    """Test a loop where all statements and loop variables are variant."""
    cfg, analysis, _ = all_variant_analysis

    assert len(analysis.invariant_stmts) == 0

    for block in cfg.blocks.values():
        if analysis.loop_info.is_in_loop(block):
            variant_names = {v.name for v in analysis.variant_vars[block.id]}
            assert "s" in variant_names
            assert "t" in variant_names
