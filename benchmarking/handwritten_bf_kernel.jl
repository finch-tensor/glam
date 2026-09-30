using Finch
using SparseArrays
using MatrixMarket
using Printf
if !haskey(ENV, "JULIA_PYTHONCALL_EXE")
    ENV["JULIA_PYTHONCALL_EXE"] = normpath(joinpath(@__DIR__, "..", ".venv", "bin", "python"))
end
using PythonCall

function bellman_ford(G, n, src=1)
    D_prev = Tensor(Dense(Element(Inf)), n)
    @finch D_prev[src] = 0.0
    D = Tensor(Dense(Element(Inf)), n)
    any_changed = Scalar(false)

    iters = 0
    for _ in 1:n
        iters += 1

        # `D` is the buffer from two iterations ago, so first retain the
        # distances from the previous iteration before relaxing all edges.
        @finch begin
            any_changed .= false
            for i = _
                D[i] <<min>>= D_prev[i]
            end
            for j = _
                for i = _
                    let d = D_prev[j] + G[i, j]
                        D[i] <<min>>= d
                        any_changed[] |= d < D_prev[i]
                    end
                end
            end
        end

        if !any_changed[]
            break
        end
        D_prev, D = D, D_prev
    end

    return D_prev, iters
end

function bellman_ford_activeset(G, n, src=1)
    D_prev = Tensor(Dense(Element(Inf)), n)
    @finch D_prev[src] = 0.0
    D = Tensor(Dense(Element(Inf)), n)

    active_prev = Tensor(Dense(Element(false)), n)
    active_prev[src] = true
    active = Tensor(Dense(Element(false)), n)
    any_active = Scalar(false)

    iters = 0
    for t in 1:n
        iters += 1
        @finch for i = _
            if active_prev[i]
                D[i] <<min>>= D_prev[i]
            end
        end

        @finch begin
            active .= false
            for j = _
                if active_prev[j]
                    for i = _
                        let d = D_prev[j] + G[i, j]
                            D[i] <<min>>= d
                            active[i] |= d < D_prev[i]
                        end
                    end
                end
            end
        end

        @finch begin
            any_active .= false
            for i = _
                any_active[] |= active[i]
            end
        end
        if !any_active[]
            break
        end
        D_prev, D = D, D_prev
        active_prev, active = active, active_prev
    end

    return D_prev, iters
end

"""Compute the SciPy Bellman--Ford reference used by the generated-kernel benchmark."""
function scipy_reference(adjacency, source)
    scipy_csgraph = pyimport("scipy.sparse.csgraph")
    scipy_sparse = pyimport("scipy.sparse")
    return pyconvert(Vector{Float64}, scipy_csgraph.shortest_path(
        scipy_sparse.csc_matrix(adjacency), method="BF", indices=source - 1))
end

# -------------------------------------------------------------
# Load SuiteSparse HB/bcsstk15
# -------------------------------------------------------------
println("="^75)
println("Handwritten Julia Bellman-Ford on SuiteSparse HB/bcsstk15")
println("="^75)

mtx_path = "/Users/joelmathew/core/projects/thesis/benchmark-graphs/bcsstk15.mtx"
mat = MatrixMarket.mmread(mtx_path)
mat = abs.(mat)
for i in 1:length(mat.nzval)
    if mat.nzval[i] == 0.0
        mat.nzval[i] = 1.0
    end
end
n = size(mat, 1)
println("Loaded bcsstk15: Nodes n = $n, Non-zeros = $(nnz(mat))")

# Build symmetric adjacency matrix with Inf fill and 0.0 diagonal
G_dense = fill(Inf, n, n)
for i in 1:n
    G_dense[i, i] = 0.0
end
rows = rowvals(mat)
vals = nonzeros(mat)
for col in 1:n
    for j in nzrange(mat, col)
        r = rows[j]
        v = vals[j]
        G_dense[r, col] = v
        G_dense[col, r] = v
    end
end
for i in 1:n
    G_dense[i, i] = 0.0
end

println("Constructing SparseList tensor G...")
G = Tensor(Dense(SparseList(Element(Inf))), transpose(G_dense))

source = 1

# Warmup & Verification
println("Running warmup & correctness check...")
D_act, iters_act = bellman_ford_activeset(G, n, source)
D_std, iters_std = bellman_ford(G, n, source)
# SciPy's sparse reference represents absent edges as implicit zeros. Convert
# the Finch graph's Inf-filled non-edges back to that representation.
scipy_adjacency = copy(G_dense)
scipy_adjacency[.!isfinite.(scipy_adjacency)] .= 0.0
D_scipy = scipy_reference(scipy_adjacency, source)
D_active = [D_act[i] for i in 1:n]
D_standard = [D_std[i] for i in 1:n]

active_matches_scipy = all(isapprox.(D_active, D_scipy; rtol=1e-8, atol=1e-10))
standard_matches_scipy = all(isapprox.(D_standard, D_scipy; rtol=1e-8, atol=1e-10))
println("Active-set converged in: $iters_act iterations.")
println("Standard converged in: $iters_std iterations.")
println("Handwritten Julia Active-Set matches SciPy: $active_matches_scipy")
println("Handwritten Julia Standard matches SciPy: $standard_matches_scipy")
active_matches_scipy || error("active-set Bellman-Ford does not match SciPy")
standard_matches_scipy || error("standard Bellman-Ford does not match SciPy")

# -------------------------------------------------------------
# Benchmarking
# -------------------------------------------------------------
println("\nRunning 5 timed benchmark iterations...")
times_act = Float64[]
times_std = Float64[]
for _ in 1:5
    t0 = time_ns()
    bellman_ford_activeset(G, n, source)
    push!(times_act, (time_ns() - t0) / 1e6)

    t0 = time_ns()
    bellman_ford(G, n, source)
    push!(times_std, (time_ns() - t0) / 1e6)
end

mean_act = sum(times_act) / length(times_act)
min_act = minimum(times_act)
mean_std = sum(times_std) / length(times_std)
min_std = minimum(times_std)

println("\n" * "="^75)
println("Performance Results on SuiteSparse HB/bcsstk15 ($n nodes)")
println("="^75)
@printf("  Active-Set Bellman-Ford (Finch):       %7.2f ms (min: %7.2f ms)\n", mean_act, min_act)
@printf("    Per-iteration average (%d iters):     %7.3f ms / iter\n", iters_act, mean_act / iters_act)
@printf("  Standard Bellman-Ford (Finch):         %7.2f ms (min: %7.2f ms)\n", mean_std, min_std)
@printf("    Per-iteration average (%d iters):     %7.3f ms / iter\n", iters_std, mean_std / iters_std)
println("="^75)
