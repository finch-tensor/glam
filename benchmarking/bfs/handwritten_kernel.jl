using Finch
using SparseArrays
using MatrixMarket
using Printf
if !haskey(ENV, "JULIA_PYTHONCALL_EXE")
    ENV["JULIA_PYTHONCALL_EXE"] = normpath(joinpath(@__DIR__, "..", "..", ".venv", "bin", "python"))
end
using PythonCall

# Kernels below are copied from GlamBenchmarks/graphs/bfs_finch.jl.

#pull is row-major
#push is col-major

V = Tensor(Dense(Element(false)))
P = Tensor(Dense(Element(0)))
F = Tensor(SparseByteMap(Pattern()))
_F = Tensor(SparseByteMap(Pattern()))
p = ShortCircuitScalar{0}()
A = Tensor(Dense(SparseList(Pattern())))
AT = Tensor(Dense(SparseList(Pattern())))

eval(@finch_kernel function bfs_push_kernel(_F, F, A, V, P)
    _F .= false
    for j=_, k=_
        if F[j] && A[k, j] && !(V[k])
            _F[k] |= true
            P[k] <<choose(0)>>= j #Only set the parent for this vertex
        end
    end
    return _F
end)
function bfs_push(_F, F, A, V, P)
    return bfs_push_kernel(_F, F, A, V, P)
end

eval(@finch_kernel function bfs_pull_kernel(_F, F, AT, V, P, p)
    _F .= false
    for k=_
        if !V[k]
            p .= 0
            for j=_
                if F[follow(j)] && AT[j, k]
                    p[] <<choose(0)>>= j #Only set the parent for this vertex
                end
            end
            if p[] != 0
                _F[k] |= true
                P[k] = p[]
            end
        end
    end
    return _F
end)

function bfs_pull(_F, F, AT, V, P)
    p = ShortCircuitScalar{0}()
    return bfs_pull_kernel(_F, F, AT, V, P, p)
end

"""
    bfs(edges; [source])

Calculate a breadth-first search on the graph specified by the `edges` adjacency
matrix. Return the parent of each node and the number of frontier expansions.
"""
function bfs_kernel(edges, edgesT, source=5, alpha = 0.01)
    (n, m) = size(edges)
    edges = pattern!(edges)

    @assert n == m
    F = Tensor(SparseByteMap(Pattern()), n)
    _F = Tensor(SparseByteMap(Pattern()), n)
    @finch F[source] = true
    F_nnz = 1

    V = Tensor(Dense(Element(false)), n)
    @finch V[source] = true

    P = Tensor(Dense(Element(0)), n)
    @finch P[source] = source

    iters = 0
    while F_nnz > 0
        iters += 1
        if F_nnz/m > alpha
            bfs_pull(_F, F, edgesT, V, P)
        else
            bfs_push(_F, F, edges, V, P)
        end
        c = Scalar(0)
        @finch begin
            for k=_
                let _f = _F[k]
                    V[k] |= _f
                    c[] += _f
                end
            end
        end
        (F, _F) = (_F, F)
        F_nnz = c[]
    end
    return P, iters
end

"""Compute SciPy BFS levels from source; unreachable nodes are Inf."""
function scipy_levels(adjacency, source)
    scipy_csgraph = pyimport("scipy.sparse.csgraph")
    scipy_sparse = pyimport("scipy.sparse")
    I, J, _ = findnz(adjacency)
    sp_adj = scipy_sparse.csr_matrix(
        (ones(length(I)), (I .- 1, J .- 1)), shape=size(adjacency))
    return pyconvert(Vector{Float64}, scipy_csgraph.shortest_path(
        sp_adj, unweighted=true, indices=source - 1))
end

"""Check that every parent is reachable one level closer to the source."""
function parents_match_levels(parents, levels, source)
    for i in eachindex(parents)
        if i == source
            parents[i] == source || return false
        elseif !isfinite(levels[i])
            parents[i] == 0 || return false
        else
            parents[i] != 0 || return false
            levels[parents[i]] == levels[i] - 1 || return false
        end
    end
    return true
end

# -------------------------------------------------------------
# Load SuiteSparse SNAP/soc-Epinions1
# -------------------------------------------------------------
println("="^75)
println("Handwritten Julia BFS on SuiteSparse SNAP/soc-Epinions1")
println("="^75)

mtx_path = "/Users/joelmathew/core/projects/thesis/benchmark-graphs/soc-Epinions1.mtx"
mat = SparseMatrixCSC(MatrixMarket.mmread(mtx_path))
# Symmetrize, as GlamBenchmarks/graphs/run_graphs.jl does.
mat = mat + permutedims(mat)
n = size(mat, 1)
println("Loaded soc-Epinions1: Nodes n = $n, Non-zeros = $(nnz(mat))")

println("Constructing SparseList pattern tensors A and AT...")
A = pattern!(Tensor(mat))
AT = pattern!(Tensor(permutedims(mat)))

source = 1

# Warmup & Verification
println("Running warmup & correctness check...")
P_pp, iters_pp = bfs_kernel(A, AT, source)
levels = scipy_levels(mat, source)
parents_pp = [P_pp[i] for i in 1:n]

pp_matches_scipy = parents_match_levels(parents_pp, levels, source)
println("Reachable nodes: $(count(isfinite, levels)), BFS depth: $(Int(maximum(filter(isfinite, levels))))")
println("Push-pull converged in: $iters_pp iterations.")
println("Handwritten Julia Push-Pull matches SciPy: $pp_matches_scipy")
pp_matches_scipy || error("push-pull BFS does not match SciPy")

# -------------------------------------------------------------
# Benchmarking
# -------------------------------------------------------------
println("\nRunning 5 timed benchmark iterations...")
times_pp = Float64[]
for _ in 1:5
    t0 = time_ns()
    bfs_kernel(A, AT, source)
    push!(times_pp, (time_ns() - t0) / 1e6)
end

mean_pp = sum(times_pp) / length(times_pp)
min_pp = minimum(times_pp)

println("\n" * "="^75)
println("Performance Results on SuiteSparse SNAP/soc-Epinions1 ($n nodes)")
println("="^75)
@printf("  Push-Pull BFS (Finch):                 %7.2f ms (min: %7.2f ms)\n", mean_pp, min_pp)
@printf("    Per-iteration average (%d iters):     %7.3f ms / iter\n", iters_pp, mean_pp / iters_pp)
println("="^75)
