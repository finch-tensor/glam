from types import SimpleNamespace

import numpy as np

from glam.compile.julia_lowerer import JuliaLowerer, jl_alloc_str
from glam.executor import GlamExecutor
from glam.ir.assembly_nodes import (
    Break,
    ALLOCATE,
    Construct,
    Function,
    IfElse,
    OpaqueFinchKernel,
    Release,
    Return,
    While,
)
from glam.ir.core_nodes import Alias, Index, Literal
from glam.ir.formats import fiber_ftype


def test_alloc_mirrors_the_constructed_levels():
    ftype = fiber_ftype(("Dense", "SparseList"), False)

    assert jl_alloc_str(ftype, ("m", "n")) == (
        "Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel{Int64}("
        "Finch.ElementLevel(false, glam_buffer(fill(Bool(false), 0))), n, "
        "glam_index_buffer(zeros(Int64, m + 1)), glam_index_buffer(Int64[])), m))"
    )


def test_alloc_sizes_bytemaps_and_scalars():
    bytemap = fiber_ftype(("SparseByteMap",), False)
    scalar = fiber_ftype((), np.int64(3))

    assert jl_alloc_str(bytemap, ("n",)) == (
        "Finch.Tensor(Finch.SparseByteMapLevel{Int64}("
        "Finch.ElementLevel(false, glam_buffer(fill(Bool(false), n))), n, "
        "glam_index_buffer(zeros(Int64, 2)), glam_buffer(zeros(Bool, n)), "
        "glam_index_buffer(Int64[])))"
    )
    assert jl_alloc_str(scalar, ()) == (
        "Finch.Tensor(Finch.ElementLevel(3, glam_buffer(fill(Int64(3), 1))))"
    )


def test_generator_translates_control_flow():
    G, t, cond, done = Alias("G"), Alias("#G_T#0"), Alias("cond"), Alias("done")
    ftype = fiber_ftype(("Dense", "SparseList"), False)
    flag = fiber_ftype((), False)
    function = Function(
        Literal("f"),
        (G, cond),
        (
            Construct(done, flag, ALLOCATE, ()),
            While(
                cond,
                (
                    Construct(
                        t, ftype, "glam_transpose", (G, Literal(1), Literal(0))
                    ),
                    IfElse(done, (Break(),), ()),
                ),
            ),
            Return((t,)),
        ),
    )

    source = JuliaLowerer()(function, "M")
    driver = source[source.index("function f(") : source.index("function glam_call(")]
    wrapper = source[source.index("function glam_call(") :]

    assert source.startswith("module M\n")
    assert driver == (
        "function f(G, cond)\n"
        "    local done, _G_T_0\n"
        "    done = Finch.Tensor(Finch.ElementLevel(false, glam_buffer(fill(Bool(false), 1))))\n"
        "    while cond[]\n"
        "        _G_T_0 = glam_transpose(G, (1, 0,))\n"
        "        if done[]\n"
        "            break\n"
        "        end\n"
        "    end\n"
        "    return (_G_T_0, )\n"
        "end\n\n"
    )
    # The wrapper provides the given transposes to the driver.
    assert wrapper == (
        "function glam_call(sources, perms, targets, args...)\n"
        "    empty!(GLAM_TRANSPOSES)\n"
        "    empty!(GLAM_PROVIDED)\n"
        "    glam_register_transposes!(sources, perms, targets)\n"
        "    results = f(args...)\n"
        "    empty!(GLAM_TRANSPOSES)\n"
        "    empty!(GLAM_PROVIDED)\n"
        "    return results\n"
        "end\n\nend\n"
    )


def test_kernels_acquire_overwritten_arguments_from_pools_and_release_them():
    A, x, t = Alias("A"), Alias("x"), Alias("t")
    i = Index("i")
    vector = fiber_ftype(("Dense",), np.float64(0.0))
    block = OpaqueFinchKernel(
        SimpleNamespace(
            func_name="k",
            jl_code="k(A, x) = (x,)",
            dynamic_args=(),
            extents=(),
            declares=(),
        ),
        {A: vector, x: vector},
        (A,),
        (x,),
        {A: (i,), x: (i,)},
    )
    function = Function(
        Literal("f"),
        (A,),
        (block, Release(t), Release(x), Release(x), Return((x,))),
    )

    source = JuliaLowerer()(function, "M")
    pools = source[source.index("glam_alloc_1(") : source.index("function f(")]
    driver = source[source.index("function f(") : source.index("function glam_call(")]

    assert pools == (
        "glam_alloc_1(d1) = Finch.Tensor(Finch.DenseLevel("
        "Finch.ElementLevel(0.0, glam_buffer(Vector{Float64}(undef, d1))), d1))\n"
        "const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1)))\n\n"
    )
    assert driver == (
        "function f(A)\n"
        "    local x, t\n"
        "    glam_args = (A, )\n"
        "    x = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(A, 0), ))\n"
        "    (x, ) = k(A, x)\n"
        "    t = glam_release!(t, glam_args)\n"
        "    x = glam_release!(x, glam_args)\n"
        "    x = glam_release!(x, glam_args)\n"
        "    return (x, )\n"
        "end\n\n"
    )


def test_kernels_release_displaced_arguments_before_the_call():
    A, x, t = Alias("A"), Alias("x"), Alias("t")
    i = Index("i")
    vector = fiber_ftype(("Dense",), np.float64(0.0))
    block = OpaqueFinchKernel(
        SimpleNamespace(
            func_name="k",
            jl_code="k(A, x, t) = (t,)",
            dynamic_args=(),
            extents=(),
            declares=(),
        ),
        {A: vector, x: vector, t: vector},
        (A, x),
        (x,),
        {A: (i,), x: (i,), t: (i,)},
        (x,),
    )
    function = Function(Literal("f"), (A, x), (block, Return((x,))))

    source = JuliaLowerer()(function, "M")
    driver = source[source.index("function f(") : source.index("function glam_call(")]

    assert driver == (
        "function f(A, x)\n"
        "    local t\n"
        "    glam_args = (A, x, )\n"
        "    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(A, 0), ))\n"
        "    glam_release!(x, glam_args)\n"
        "    (x, ) = k(A, x, t)\n"
        "    return (x, )\n"
        "end\n\n"
    )


def test_kernels_release_reallocated_arguments_before_allocating_them():
    A, x = Alias("A"), Alias("x")
    i = Index("i")
    vector = fiber_ftype(("Dense",), np.float64(0.0))
    block = OpaqueFinchKernel(
        SimpleNamespace(
            func_name="k",
            jl_code="k(A, x) = (x,)",
            dynamic_args=(),
            extents=(),
            declares=(),
        ),
        {A: vector, x: vector},
        (A,),
        (x,),
        {A: (i,), x: (i,)},
        reallocated=(x,),
    )
    function = Function(
        Literal("f"), (A,), (Construct(x, vector, ALLOCATE, (Literal(4),)), block, Return((x,)))
    )

    source = JuliaLowerer()(function, "M")
    driver = source[source.index("function f(") : source.index("function glam_call(")]
    lines = driver.splitlines()

    release = lines.index("    x = glam_release!(x, glam_args)")
    assert lines[release + 1] == (
        "    x = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(A, 0), ))"
    )


def test_kernels_swap_buffers_after_allocating_the_destination():
    D, D_old = Alias("D"), Alias("D_old")
    i, j = Index("i"), Index("j")
    vector = fiber_ftype(("Dense",), np.float64(0.0))
    block = OpaqueFinchKernel(
        SimpleNamespace(
            func_name="k",
            jl_code="k(D_old, D) = (D, D_old)",
            dynamic_args=(),
            extents=(),
            declares=(),
        ),
        {D_old: vector, D: vector},
        (D,),
        (D, D_old),
        {D_old: (j,), D: (i,)},
        pre_buffer_swap=((D_old, D),),
    )
    function = Function(Literal("f"), (D,), (block, Return((D, D_old))))

    source = JuliaLowerer()(function, "M")
    driver = source[source.index("function f(") : source.index("function glam_call(")]

    assert driver == (
        "function f(D)\n"
        "    local D_old\n"
        "    D_old = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))\n"
        "    D_old, D = D, D_old\n"
        "    (D, D_old, ) = k(D_old, D)\n"
        "    return (D, D_old, )\n"
        "end\n\n"
    )


def test_kernels_whose_swap_source_is_no_argument_take_its_tensor():
    D, D_old, t = Alias("D"), Alias("D_old"), Alias("t")
    i = Index("i")
    vector = fiber_ftype(("Dense",), np.float64(0.0))
    block = OpaqueFinchKernel(
        SimpleNamespace(
            func_name="k",
            jl_code="k(D_old, t) = (t,)",
            dynamic_args=(),
            extents=(),
            declares=(),
        ),
        {D_old: vector, t: vector},
        (D,),
        (D,),
        {D_old: (i,), t: (i,)},
        pre_buffer_swap=((D_old, D),),
    )
    function = Function(Literal("f"), (D,), (block, Return((D,))))

    source = JuliaLowerer()(function, "M")
    driver = source[source.index("function f(") : source.index("function glam_call(")]

    assert driver == (
        "function f(D)\n"
        "    local D_old, t\n"
        "    D_old = D\n"
        "    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_old, 0), ))\n"
        "    (D, ) = k(D_old, t)\n"
        "    return (D, )\n"
        "end\n\n"
    )


def test_generator_renames_aliases_which_shadow_julia_names():
    generator = JuliaLowerer()

    assert generator.get_or_create_julia_name(Alias("end")) == "_end"
    assert generator.get_or_create_julia_name(Alias("#a")) == "_a"
    assert generator.get_or_create_julia_name(Alias("_a")) == "_a_1"


def test_executor_dumps_the_module_it_runs():
    executor = GlamExecutor(
        """
        function f(A)
            s[] = 10
            s[] += A[i]
            return s
        end

        A: Tensor(Dense(Element(0)))
        s: Scalar(0)
        """,
    )

    source = executor.julia_module.source
    assert f"module {executor.julia_module.module_name}\n" in source
    assert "Finch.@finch_kernel function kernel_" in source
