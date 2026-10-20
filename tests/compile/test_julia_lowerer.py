import numpy as np

from glam.compile.julia_lowerer import JuliaLowerer, jl_alloc_str
from glam.executor import GlamExecutor
from glam.ir.assembly_nodes import (
    Break,
    Function,
    IfElse,
    Initialize,
    Return,
    Transpose,
    While,
)
from glam.ir.core_nodes import Alias, Literal
from glam.ir.formats import fiber_ftype


def test_alloc_mirrors_the_constructed_levels():
    ftype = fiber_ftype(("Dense", "SparseList"), False)

    assert jl_alloc_str(ftype, ("m", "n")) == (
        "Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel("
        "Finch.ElementLevel(false, fill(Bool(false), 0)), n, "
        "Finch.PlusOneVector(zeros(Int64, m + 1)), Finch.PlusOneVector(Int64[])), m))"
    )


def test_alloc_sizes_bytemaps_and_scalars():
    bytemap = fiber_ftype(("SparseByteMap",), False)
    scalar = fiber_ftype((), np.int64(3))

    assert jl_alloc_str(bytemap, ("n",)) == (
        "Finch.Tensor(Finch.SparseByteMapLevel("
        "Finch.ElementLevel(false, fill(Bool(false), n)), n, "
        "Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, n), "
        "Finch.PlusOneVector(Int64[])))"
    )
    assert jl_alloc_str(scalar, ()) == (
        "Finch.Tensor(Finch.ElementLevel(3, fill(Int64(3), 1)))"
    )


def test_generator_translates_control_flow():
    G, t, cond, done = Alias("G"), Alias("#G_T#0"), Alias("cond"), Alias("done")
    ftype = fiber_ftype(("Dense", "SparseList"), False)
    flag = fiber_ftype((), False)
    function = Function(
        Literal("f"),
        (G, cond),
        (
            Initialize(done, flag, ()),
            While(
                cond,
                (
                    Transpose(t, G, ftype),
                    IfElse(done, (Break(),), ()),
                ),
            ),
            Return((t,)),
        ),
    )

    source = JuliaLowerer()(function, "M")
    driver = source[source.index("function f(") :]

    assert source.startswith("module M\n")
    assert driver == (
        "function f(G, cond)\n"
        "    local done, _G_T_0\n"
        "    done = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))\n"
        "    while cond[]\n"
        "        _G_T_0 = glam_transpose(G)\n"
        "        if done[]\n"
        "            break\n"
        "        end\n"
        "    end\n"
        "    return (_G_T_0, )\n"
        "end\n\nend\n"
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
        use_interpreter=False,
    )

    source = executor.julia_module.source
    assert f"module {executor.julia_module.module_name}\n" in source
    assert "Finch.@finch_kernel function kernel_" in source
