using Finch
using SparseArrays
using MatrixMarket
using Printf

function bellman_ford_activeset_inlined(G, n, src=1)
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

function bellman_ford_standard_ref(G, n, max_iters, src=1)
    D = Tensor(Dense(Element(Inf)), n)
    @finch D[src] = 0.0
    D_next = Tensor(Dense(Element(Inf)), n)

    for t in 1:max_iters
        @finch begin
            D_next .= Inf
            for j = _
                for i = _
                    D_next[i] <<min>>= D[j] + G[i, j]
                end
            end
        end
        D, D_next = D_next, D
    end
    return D
end

# -------------------------------------------------------------
# Load SuiteSparse HB/bcsstk15
# -------------------------------------------------------------
println("="^75)
println("Inlined Julia Active-Set Bellman-Ford on SuiteSparse HB/bcsstk15")
println("="^75)

mtx_path = "/Users/joelmathew/core/projects/thesis/finch-tensor/bcsstk15/bcsstk15.mtx"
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
D_act, iters = bellman_ford_activeset_inlined(G, n, source)
D_std = bellman_ford_standard_ref(G, n, iters, source)

is_exact = (D_act == D_std)
println("Converged in: $iters iterations.")
println("Exact match with standard Bellman-Ford: $is_exact")

# -------------------------------------------------------------
# Benchmarking
# -------------------------------------------------------------
println("\nRunning 5 timed benchmark iterations...")
times_act = Float64[]
for _ in 1:5
    t0 = time_ns()
    bellman_ford_activeset_inlined(G, n, source)
    push!(times_act, (time_ns() - t0) / 1e6)
end

mean_act = sum(times_act) / length(times_act)
min_act = minimum(times_act)

println("\n" * "="^75)
println("Performance Results on SuiteSparse HB/bcsstk15 ($n nodes, $iters iters)")
println("="^75)
@printf("  Inlined Julia Active-Set (Finch):     %7.2f ms (min: %7.2f ms)\n", mean_act, min_act)
@printf("  Per-iteration average:                 %7.3f ms / iter\n", mean_act / iters)
println("="^75)