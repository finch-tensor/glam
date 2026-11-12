from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from glam.ir.assembly_nodes import (
    Break,
    Function,
    ALLOCATE,
    Construct,
    IfElse,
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
    function = Function(Literal("f"), args, bodies)
    return InsertReleases().run(function, PassContext())


def test_kernel_releases_an_argument_after_its_last_read():
    first = kernel((A, x), (A,), (x,))
    second = kernel((x, y), (x,), (y,))

    result = run(first, second, Return((y,)))

    assert result.bodies == (first, second, Release(x), Return((y,)))


def test_kernel_releases_storage_its_result_displaces():
    move = kernel((x, y), (x,), (x,), sources={x: y})
    init = Construct(x, VECTOR, ALLOCATE, ())

    result = run(init, move, Return((x,)))

    assert result.bodies == (init, replace(move, displaced=(x,)), Return((x,)))


def test_kernel_releases_storage_allocated_for_the_call_its_result_displaces():
    move = kernel((A, x, y), (A,), (x,), sources={x: y})

    result = run(move, Return((x,)))

    assert result.bodies == (replace(move, displaced=(x,)), Return((x,)))


def test_kernel_does_not_release_a_displaced_argument():
    move = kernel((A, y), (A,), (A,), sources={A: y})

    result = run(move, Return((A,)))

    assert result.bodies == (move, Return((A,)))


def test_kernel_does_not_release_a_displaced_tensor_another_alias_holds():
    split = kernel((A, x), (A,), (x, y), sources={y: x})
    move = kernel((x, B), (x,), (x,), sources={x: B})

    result = run(split, move, Return((x, y)))

    assert result.bodies == (split, move, Return((x, y)))


def test_kernel_releases_storage_allocated_for_the_call_nothing_reads():
    unread = kernel((A, x), (A,), (A,))

    result = run(unread, Return((A,)))

    assert result.bodies == (unread, Release(x), Return((A,)))


def test_arguments_are_never_released():
    read = kernel((A, x), (A,), (x,))

    result = run(read, Return((x,)))

    assert result.bodies == (read, Return((x,)))


def test_alias_which_may_hold_an_argument_is_not_released():
    move = kernel((A, B), (A,), (B,), sources={B: A})
    read = kernel((B, y), (B,), (y,))

    result = run(
        IfElse(c, (move,), (Construct(B, VECTOR, ALLOCATE, ()),)),
        read,
        Return((y,)),
        args=(A, c),
    )

    assert result.bodies[1:] == (read, Return((y,)))


def test_branches_release_what_only_the_other_branch_reads():
    read = kernel((x, y), (x,), (y,))
    init = Construct(y, VECTOR, ALLOCATE, ())

    result = run(
        Construct(x, VECTOR, ALLOCATE, ()),
        IfElse(c, (read,), (init,)),
        Return((y,)),
        args=(c,),
    )

    (branch,) = result.bodies[1:2]
    assert branch.if_bodies == (read, Release(x))
    assert branch.else_bodies == (init, Release(x))


def test_join_does_not_release_what_every_predecessor_released():
    read = kernel((x, y), (x,), (y,))
    init = Construct(y, VECTOR, ALLOCATE, ())
    after = kernel((y, B), (y,), (B,))

    result = run(
        Construct(x, VECTOR, ALLOCATE, ()),
        IfElse(c, (read,), (init,)),
        after,
        Return((B,)),
        args=(c,),
    )

    assert result.bodies[2:] == (after, Release(y), Return((B,)))


def test_tensor_rebound_after_its_release_is_released_again():
    init = Construct(x, VECTOR, ALLOCATE, ())

    result = run(init, init, Return((A,)))

    assert result.bodies == (init, Release(x), init, Release(x), Return((A,)))


def test_loops_do_not_release_again_what_was_released_before_them():
    init = Construct(x, VECTOR, ALLOCATE, ())
    read = kernel((x, y), (x,), (y,))
    # The body only overwrites the condition c, an argument.
    step = kernel((c,), (c,), (c,))

    result = run(init, read, While(c, (step,)), Return((y,)), args=(c,))

    assert result.bodies == (init, read, Release(x), While(c, (step,)), Return((y,)))


def test_loops_release_on_entry_to_their_body_and_on_exit():
    # The body reads x, then overwrites the condition c.
    step = kernel((x, c), (x,), (x, c))

    result = run(
        Construct(x, VECTOR, ALLOCATE, ()),
        Construct(c, FLAG, ALLOCATE, ()),
        While(c, (step,)),
        Return((x,)),
        args=(),
    )

    assert result.bodies[2] == While(c, (Release(c), step))
    assert result.bodies[3:] == (Release(c), Return((x,)))


def test_loops_which_break_release_on_exit_what_every_path_holds():
    # The body reads x, then overwrites the condition c and breaks on it.
    step = kernel((x, c), (x,), (x, c))

    result = run(
        Construct(x, VECTOR, ALLOCATE, ()),
        Construct(c, FLAG, ALLOCATE, ()),
        While(c, (step, IfElse(c, (Break(),), ()))),
        Return((x,)),
        args=(),
    )

    assert result.bodies[2] == While(c, (Release(c), step, IfElse(c, (Break(),), ())))
    assert result.bodies[3:] == (Release(c), Return((x,)))


def test_loops_do_not_release_what_their_body_may_first_bind():
    # y is first bound by the loop body and read after the loop.
    step = kernel((c, y), (c,), (c, y))

    result = run(While(c, (step,)), Return((y,)), args=(c,))

    assert result.bodies == (While(c, (step,)), Return((y,)))


def test_tensors_live_in_two_aliases_are_never_released():
    split = kernel((A, x), (A,), (x, y), sources={y: x})
    read = kernel((x, y, B), (x, y), (B,))

    result = run(split, read, Return((B,)))

    assert result.bodies == (split, read, Return((B,)))


def test_swap_moves_ownership_of_its_source_to_its_destination():
    # y takes the tensor of x before the call, and x the storage of y.
    swap = replace(kernel((x, y), (x,), (x, y)), pre_buffer_swap=((y, x),))
    init = Construct(x, VECTOR, ALLOCATE, ())

    result = run(init, swap, Return((x,)))

    assert result.bodies == (init, swap, Release(y), Return((x,)))


def test_swap_does_not_release_an_argument_its_destination_takes():
    swap = replace(kernel((x, y), (x,), (x, y)), pre_buffer_swap=((y, x),))

    result = run(swap, Return((x,)), args=(x,))

    assert result.bodies == (swap, Return((x,)))


def test_swap_whose_source_the_kernel_no_longer_takes_keeps_its_tensor():
    # y takes the tensor of x, which the call rebinds to B.
    swap = replace(
        kernel((y, B), (x,), (x,), sources={x: B}), pre_buffer_swap=((y, x),)
    )
    init = Construct(x, VECTOR, ALLOCATE, ())

    result = run(init, swap, Return((x,)))

    assert result.bodies == (init, swap, Release(y), Return((x,)))


def test_kernel_releases_a_dead_tensor_it_reallocates():
    # x is read when d holds and reallocated when it does not. Liveness takes
    # the path through both branches on d which reads x after it was
    # reallocated, so x is not released after its last read, but before the
    # kernel reallocating it instead.
    d = Alias("d")
    read = kernel((x, y), (x,), (y,))
    rebind = kernel((A, x), (A,), (x,))
    step = kernel((c,), (c,), (c,))

    result = run(
        Construct(x, VECTOR, ALLOCATE, ()),
        While(c, (IfElse(d, (read,), ()), IfElse(d, (), (rebind,)), step)),
        Return((y,)),
        args=(A, c, d),
    )

    (loop,) = (body for body in result.bodies if isinstance(body, While))
    (_, branch, _) = loop.bodies
    assert branch.else_bodies == (replace(rebind, reallocated=(x,)),)


def test_kernel_does_not_release_again_what_was_released_before_it():
    init = Construct(x, VECTOR, ALLOCATE, ())
    rebind = kernel((A, x), (A,), (x,))

    result = run(init, rebind, Return((x,)))

    assert result.bodies == (init, Release(x), rebind, Return((x,)))
