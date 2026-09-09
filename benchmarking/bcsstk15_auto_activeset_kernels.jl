using Finch
using LinearAlgebra
using MatrixMarket
if !haskey(ENV, "JULIA_PYTHONCALL_EXE")
    ENV["JULIA_PYTHONCALL_EXE"] = normpath(joinpath(@__DIR__, "..", ".venv", "bin", "python"))
end
using PythonCall
using SparseArrays

# Runtime helper installed by Finch's Python Julia bridge. It is deliberately
# outside the emitted kernel blocks.
first_arg(x, y...) = x

# These blocks are copied verbatim from the Julia backend while executing
# bellman_ford_auto_activeset in benchmark_bcsstk15.py.
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.PatternLevel(), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
    Finch.@finch_kernel function kernel_f3c3f815f43b43e5b74ae9fdf53a9eae(v0,v1,v2)
        v2 .= 0.0
        for v3 = _
            v2[v3] = first_arg(v0[],v1[v3])
        end
        return v2
    end
end)

eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
    Finch.@finch_kernel function kernel_3059bbfb0b9349fba25bebd01853a6d9(v0)
        return v0
    end
end)

eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    Finch.@finch_kernel function kernel_d120b49c5396420e8c0c1f9cff3a4999(v0,v1,v2)
        v2 .= false
        for v3 = _
            v2[v3] = (v0[v3] == v1[])
        end
        return v2
    end
end)

eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
    Finch.@finch_kernel function kernel_11113cea04c44b2e8097cd3e4d8ce4e5(v0,v1,v2,v3)
        v3 .= 0.0
        for v4 = _
            v3[v4] = ifelse(v0[v4],v1[],v2[v4])
        end
        return v3
    end
end)

eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.PatternLevel(), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    Finch.@finch_kernel function kernel_74e23e305c25490680242d9425ba1c6c(v0,v1,v2)
        v2 .= false
        for v3 = _
            v2[v3] = first_arg(v0[],v1[v3])
        end
        return v2
    end
end)

eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6382a16461574f4092531d21bdcd1269(v0,v1)
        v1 .= false
        for v2 = _
            v1[] |= Bool(v0[v2])
        end
        return v1
    end
end)

eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int,true}(Finch.ElementLevel(Inf, Float64[]), 1, 1, Finch.PlusOneVector(Int64[]), UInt8[], Tuple{Int64,Int64,Int64}[], Int64[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    Finch.@finch_kernel function kernel_68bbe7ff8aff46e9ae4b7ac69e30593f(v0,v1,v2,v3,v4,v5,v6)
        v4 .= Inf
        for v7 = _
            for v8 = _
                v4[v8] <<min>>= (ifelse(v1[v7],v0[v7],v2[]) + v3[v8,v7])
            end
        end
        v5 .= 0.0
        for v9 = _
            v5[v9] = min(v0[v9],v4[v9])
        end
        v6 .= false
        for v10 = _
            v6[v10] = (v5[v10] != v0[v10])
        end
        return v5,v6
    end
end)

# This is the relaxation kernel emitted by the Python benchmark when `G` is
# built with `ft.asarray(mat.toarray())`: both tensor dimensions are dense.
# Keep this separate from the older sparse-input capture above so this file can
# be used to compare the same storage representation as the Python path.
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    Finch.@finch_kernel function kernel_dense_auto_activeset(v0,v1,v2,v3,v4,v5,v6)
        v4 .= Inf
        for v7 = _
            for v8 = _
                v4[v8] <<min>>= (ifelse(v1[v7],v0[v7],v2[]) + v3[v8,v7])
            end
        end
        v5 .= 0.0
        for v9 = _
            v5[v9] = min(v0[v9],v4[v9])
        end
        v6 .= false
        for v10 = _
            v6[v10] = (v5[v10] != v0[v10])
        end
        return v5,v6
    end
end)

"""Run the auto-active-set Bellman-Ford kernels emitted by Glam.

The orchestration mirrors `bellman_ford_auto_activeset`: initialize the
distance and active tensors, then relax until no distance changes or
`max_iter` iterations have run. `source` is a Julia (one-based) vertex index.
"""
function bellman_ford_auto_activeset_generated(G, n, max_iter; source=1)
    pattern = Tensor(Dense(Pattern()), n)
    zero_scalar = Tensor(Element(0.0))
    false_scalar = Tensor(Element(false))
    source_scalar = Tensor(Element(0, [Int64(source)]))
    indices = kernel_3059bbfb0b9349fba25bebd01853a6d9(
        Tensor(Dense(Element(0)), collect(Int64(1):Int64(n)))).v0

    # The Python bridge pins dynamic fills at call time. The emitted prototypes
    # retain zero fills, so invoke these two initialization kernels as emitted
    # and supply the runtime Inf fill through dense physical storage below.
    kernel_f3c3f815f43b43e5b74ae9fdf53a9eae(zero_scalar, pattern,
        Tensor(Dense(Element(0.0)), n)).v2
    distances = Tensor(Dense(Element(0.0)), fill(Inf, n))
    source_mask = kernel_d120b49c5396420e8c0c1f9cff3a4999(indices, source_scalar,
        Tensor(Dense(Element(false)), n)).v2
    distances = kernel_11113cea04c44b2e8097cd3e4d8ce4e5(source_mask, zero_scalar,
        distances, Tensor(Dense(Element(0.0)), n)).v3
    kernel_74e23e305c25490680242d9425ba1c6c(false_scalar, pattern,
        Tensor(Dense(Element(false)), n)).v2
    active = source_mask

    inactive_distance = Tensor(Element(0.0, [Inf]))
    any_active = Tensor(Element(false))
    iteration = 0
    while iteration < max_iter
        any_active = kernel_6382a16461574f4092531d21bdcd1269(active, any_active).v1
        !any_active[] && break
        # The dense-input Python kernel also materializes its min-reduction
        # accumulator densely (its fourth argument is a DenseLevel).
        tentative = Tensor(Dense(Element(Inf)), n)
        next_distances = Tensor(Dense(Element(0.0)), n)
        next_active = Tensor(Dense(Element(false)), n)
        result = kernel_dense_auto_activeset(
            distances, active, inactive_distance, G, tentative, next_distances, next_active)
        distances, active = result.v5, result.v6
        iteration += 1
    end
    return distances, iteration
end

function load_bcsstk15_graph(path)
    matrix = MatrixMarket.mmread(path)
    matrix.nzval .= abs.(matrix.nzval)
    matrix.nzval[matrix.nzval .== 0.0] .= 1.0
    # Keep the matrix used by the SciPy reference and the generated kernel in
    # lockstep with ``load_bcsstk15`` in benchmark_bcsstk15.py.
    matrix[diagind(matrix)] .= 0.0
    n = size(matrix, 1)
    # Match Python's `graph = mat.toarray()` followed by replacement of every
    # zero with Inf and restoration of the zero-cost diagonal. This deliberately
    # creates a dense × dense Finch tensor, including explicit Inf non-edges.
    graph = Matrix(matrix)
    graph[graph .== 0.0] .= Inf
    graph[diagind(graph)] .= 0.0
    return Tensor(Dense(Dense(Element(0.0))), graph), matrix, n
end

function matches_scipy(distances, matrix, n)
    scipy_csgraph = pyimport("scipy.sparse.csgraph")
    scipy_sparse = pyimport("scipy.sparse")
    scipy_matrix = scipy_sparse.csc_matrix(matrix)
    reference = pyconvert(Vector{Float64}, scipy_csgraph.shortest_path(
        scipy_matrix, method="BF", indices=0))
    generated = [distances[i] for i in 1:n]
    return all(isapprox.(generated, reference; rtol=1e-8, atol=1e-10))
end

"""Compute the same SciPy Bellman--Ford reference used by the Python benchmark."""
function scipy_reference(matrix)
    scipy_csgraph = pyimport("scipy.sparse.csgraph")
    scipy_sparse = pyimport("scipy.sparse")
    return pyconvert(Vector{Float64}, scipy_csgraph.shortest_path(
        scipy_sparse.csc_matrix(matrix), method="BF", indices=0))
end

function verify_with_scipy(path)
    G, matrix, n = load_bcsstk15_graph(path)
    distances, iterations = bellman_ford_auto_activeset_generated(G, n, n; source=1)
    matches = matches_scipy(distances, matrix, n)
    println("Converged in $iterations iterations.")
    println("Generated Julia kernels match SciPy: $matches")
    return matches
end

"""Time the generated implementation as the auto-active-set portion of the Python benchmark does."""
function benchmark_generated(path; runs=5)
    G, matrix, n = load_bcsstk15_graph(path)
    println("="^70)
    println("Generated Julia Auto Active-Set BF on SuiteSparse HB/bcsstk15")
    println("="^70)
    println("Matrix: HB/bcsstk15 | Nodes (n): $n | Non-zeros: $(nnz(matrix))")

    # This is intentionally performed before the generated-kernel warmup, as
    # it is in run_benchmark in benchmark_bcsstk15.py.
    println("\nComputing SciPy reference shortest path...")
    t0 = time_ns()
    reference = scipy_reference(matrix)
    scipy_time_ms = (time_ns() - t0) / 1e6
    println("  SciPy time: $(round(scipy_time_ms; digits=2)) ms")
    println("  Graph converges in 39 iterations (source node 0)\n")

    println("-"^70)
    println("1. Auto Active-Set Optimized BF (Standard BF with active-set opt)")
    println("-"^70)

    # Warmup includes Julia/Finch compilation, matching the Python benchmark.
    t0 = time_ns()
    distances, iterations = bellman_ford_auto_activeset_generated(G, n, n; source=1)
    first_run_ms = (time_ns() - t0) / 1e6
    println("First run (JIT + Execution): $(round(first_run_ms; digits=2)) ms")

    generated = [distances[i] for i in 1:n]
    matches = all(isapprox.(generated, reference; rtol=1e-8, atol=1e-10))
    println("\n" * "="^70)
    println("Verification")
    println("="^70)
    println("  Auto Active-Set matches SciPy: $matches")
    matches || error("generated kernels do not match SciPy")

    times_ms = Float64[]
    for _ in 1:runs
        t0 = time_ns()
        bellman_ford_auto_activeset_generated(G, n, n; source=1)
        push!(times_ms, (time_ns() - t0) / 1e6)
    end
    mean_ms = sum(times_ms) / length(times_ms)
    std_ms = sqrt(sum((time - mean_ms)^2 for time in times_ms) / length(times_ms))
    println("  Execution time ($runs runs): $(round(mean_ms; digits=2)) ms ± $(round(std_ms; digits=2)) ms (min: $(round(minimum(times_ms); digits=2)) ms)")
    println("\n" * "="^70)
    println("Summary of Performance Comparison")
    println("="^70)
    println("  SciPy sparse BF:                      $(round(scipy_time_ms; digits=2)) ms")
    println("  Auto Active-Set Finch (39 iters):      $(round(mean_ms; digits=2)) ms")
    println("="^70)
    return (; scipy_time_ms, first_run_ms, times_ms, mean_ms, std_ms, iterations, matches)
end

if abspath(PROGRAM_FILE) == @__FILE__
    graph_path = joinpath(@__DIR__, "..", "..", "benchmark-graphs", "bcsstk15.mtx")
    benchmark_generated(graph_path)
end
