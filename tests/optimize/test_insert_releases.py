from types import SimpleNamespace

import numpy as np
import pytest

from glam.ir.assembly_nodes import (
    Break,
    Function,
    IfElse,
    Initialize,
    OpaqueFinchKernel,
    Release,
    Return,
    While,
)
from glam.ir.core_nodes import Alias, Literal
from glam.ir.formats import fiber_ftype
from glam.passes.assembly_optimize import insert_releases
from glam.passes.assembly_optimize.insert_releases import InsertReleases
from glam.passes.passes import PassContext

A, B, x, y, c = (Alias(name) for name in ("A", "B", "x", "y", "c"))
VECTOR = fiber_ftype(("Dense",), np.float64(0.0))
FLAG = fiber_ftype((), False)


@pytest.fixture(autouse=True)
def fake_returned_positions(monkeypatch):
    """Fake kernels hold the positions of their returned arguments as their
    program."""
    monkeypatch.setattr(
        insert_releases, "returned_argument_positions", tuple, raising=True
    )


def kernel(arguments, live_args, produced, sources=None):
    """A kernel whose produced aliases are bound to the arguments named by
    sources, or else to the arguments of the same name."""
    args = tuple(arguments)
    sources = sources or {}
    positions = [args.index(sources.get(alias, alias)) for alias in produced]
    return OpaqueFinchKernel(
        SimpleNamespace(finch_program=positions, func_name="k", extents=()),
        {alias: FLAG if alias == c else VECTOR for alias in args},
        tuple(live_args),
        tuple(produced),
        {alias: () for alias in args},
    )


def run(*bodies, args=(A,)):
    context = PassContext()
    function = Function(Literal("f"), args, bodies)
    return InsertReleases().run(function, context), context


def test_kernel_releases_an_argument_after_its_last_read():
    first = kernel((A, x), (A,), (x,))
    second = kernel((x, y), (x,), (y,))

    result, _ = run(first, second, Return((y,)))

    assert result.bodies[0].releases == ()
    assert result.bodies[1].releases == (Release(x),)


def test_kernel_releases_storage_its_result_displaces():
    move = kernel((x, y), (x,), (x,), sources={x: y})

    result, _ = run(Initialize(x, VECTOR, ()), move, Return((x,)))

    assert result.bodies[1].releases == (Release(x),)


def test_kernel_releases_storage_allocated_for_the_call_nothing_reads():
    unread = kernel((A, x), (A,), (A,))

    result, _ = run(unread, Return((A,)))

    assert result.bodies[0].releases == (Release(x),)


def test_arguments_are_never_released():
    read = kernel((A, x), (A,), (x,))

    result, context = run(read, Return((x,)))

    assert result.bodies[0].releases == ()
    assert context.get_result(InsertReleases) == {x}


def test_alias_which_may_hold_an_argument_is_released_unless_it_does():
    move = kernel((A, B), (A,), (B,), sources={B: A})
    read = kernel((B, y), (B,), (y,))

    result, context = run(
        IfElse(c, (move,), (Initialize(B, VECTOR, ()),)),
        read,
        Return((y,)),
        args=(A, c),
    )

    assert result.bodies[1].releases == (Release(B, may_borrow=True),)
    assert B not in context.get_result(InsertReleases)


def test_branches_release_what_only_the_other_branch_reads():
    read = kernel((x, y), (x,), (y,))

    result, _ = run(
        Initialize(x, VECTOR, ()),
        IfElse(c, (read,), (Initialize(y, VECTOR, ()),)),
        Return((y,)),
        args=(c,),
    )

    (branch,) = result.bodies[1:2]
    assert branch.if_bodies[0].releases == (Release(x),)
    assert branch.else_bodies[0] == Release(x)


def test_loops_release_on_entry_to_their_body_and_on_exit():
    # The body reads x, then overwrites the condition c.
    step = kernel((x, c), (x,), (x, c))

    result, _ = run(
        Initialize(x, VECTOR, ()),
        Initialize(c, FLAG, ()),
        While(c, (step,)),
        Return((x,)),
        args=(),
    )

    loop = result.bodies[2]
    assert loop.bodies[0] == Release(c)
    assert result.bodies[3:] == (Release(c), Return((x,)))


def test_loops_which_break_release_on_exit_only_when_their_condition_fails():
    # The body reads x, then overwrites the condition c and breaks on it. The
    # break has already released c, so it must not be released again.
    step = kernel((x, c), (x,), (x, c))

    result, _ = run(
        Initialize(x, VECTOR, ()),
        Initialize(c, FLAG, ()),
        While(c, (step, IfElse(c, (Break(),), ()))),
        Return((x,)),
        args=(),
    )

    loop = result.bodies[2]
    assert loop.cond == Literal(True)
    assert loop.bodies[0] == IfElse(c, (), (Release(c), Break()))
    assert result.bodies[3:] == (Return((x,)),)


def test_loops_release_what_their_body_may_first_bind_if_bound():
    # y is first bound by the loop body and read after the loop.
    step = kernel((c, y), (c,), (c, y))

    result, _ = run(While(c, (step,)), Return((y,)), args=(c,))

    loop = result.bodies[0]
    assert loop.bodies[0] == Release(y, maybe_unbound=True)


def test_tensors_live_in_two_aliases_are_never_released():
    split = kernel((A, x), (A,), (x, y), sources={y: x})
    read = kernel((x, y, B), (x, y), (B,))

    result, context = run(split, read, Return((B,)))

    assert result.bodies[1].releases == ()
    assert context.get_result(InsertReleases) == {B}
