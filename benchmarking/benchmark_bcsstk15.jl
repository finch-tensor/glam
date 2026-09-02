using Finch
using SparseArrays
using MatrixMarket
using Printf

println("="^75)
println("Pure Julia Finch: Bellman-Ford with Active-Set on SuiteSparse HB/bcsstk15")
println("="^75)

# 1. Load Matrix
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

# Build dense G with Inf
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

source = 1

# -------------------------------------------------------------
# Define Compiled Finch Kernels
# -------------------------------------------------------------

# Active-Set Relaxation Kernel with Guarded `if`
eval(let
    v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
    v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
    v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
    v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
    v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    Finch.@finch_kernel function finch_activeset_step(v0, v1, v2, v4, v5, v6)
        v4 .= Inf
        for v7 = _
            if v2[v7]
                for v8 = _
                    v4[v8] <<min>>= +(v0[v7], v1[v8, v7])
                end
            end
        end
        v5 .= 0.0
        for v9 = _
            v5[v9] = min(v0[v9], v4[v9])
        end
        v6 .= false
        for v10 = _
            v6[v10] = <(v4[v10], v0[v10])
        end
        return v5, v6
    end
end)

# Active-Set Relaxation Kernel with previous `ifelse`
eval(let
    v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
    v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
    v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
    v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
    v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
    v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    Finch.@finch_kernel function finch_activeset_ifelse_step(v0, v1, v2, v3, v4, v5, v6)
        v4 .= Inf
        for v7 = _
            for v8 = _
                v4[v8] <<min>>= +(ifelse(v2[v7], v0[v7], v3[]), v1[v8, v7])
            end
        end
        v5 .= 0.0
        for v9 = _
            v5[v9] = min(v0[v9], v4[v9])
        end
        v6 .= false
        for v10 = _
            v6[v10] = <(v4[v10], v0[v10])
        end
        return v5, v6
    end
end)

# Standard Bellman-Ford Step Kernel
eval(let
    v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
    v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
    v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
    v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
    Finch.@finch_kernel function finch_standard_step(v0, v1, v2, v3)
        v2 .= Inf
        for v7 = _
            for v8 = _
                v2[v8] <<min>>= +(v0[v7], v1[v8, v7])
            end
        end
        v3 .= 0.0
        for v9 = _
            v3[v9] = min(v0[v9], v2[v9])
        end
        return v3
    end
end)

# Termination Check Kernel
eval(let
    v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
    v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function finch_check_active(v0, v1)
        v1 .= false
        for v2 = _
            v1[] |= Bool(v0[v2])
        end
        return v1
    end
end)


# -------------------------------------------------------------
# Driver Functions
# -------------------------------------------------------------

function run_activeset_guarded(G_t, n, source=1)
    init_D = fill(Inf, n)
    init_D[source] = 0.0
    D = Tensor(DenseLevel(ElementLevel(0.0, Float64[]), n), init_D)

    init_act = fill(false, n)
    init_act[source] = true
    active = Tensor(DenseLevel(ElementLevel(false, Bool[]), n), init_act)

    chk = Tensor(ElementLevel(false, Bool[]))

    t = 0
    while t < n
        finch_check_active(active, chk)
        if !chk[]
            break
        end
        new_dists = Tensor(DenseLevel(ElementLevel(Inf, Float64[]), n))
        new_D = Tensor(DenseLevel(ElementLevel(0.0, Float64[]), n))
        new_active = Tensor(DenseLevel(ElementLevel(false, Bool[]), n))

        res = finch_activeset_step(D, G_t, active, new_dists, new_D, new_active)
        D = res.v5
        active = res.v6
        t += 1
    end
    return D, t
end

function run_activeset_ifelse(G_t, n, source=1)
    init_D = fill(Inf, n)
    init_D[source] = 0.0
    D = Tensor(DenseLevel(ElementLevel(0.0, Float64[]), n), init_D)

    init_act = fill(false, n)
    init_act[source] = true
    active = Tensor(DenseLevel(ElementLevel(false, Bool[]), n), init_act)

    inf_scalar = Tensor(ElementLevel(0.0, [Inf]))
    chk = Tensor(ElementLevel(false, Bool[]))

    t = 0
    while t < n
        finch_check_active(active, chk)
        if !chk[]
            break
        end
        new_dists = Tensor(DenseLevel(ElementLevel(Inf, Float64[]), n))
        new_D = Tensor(DenseLevel(ElementLevel(0.0, Float64[]), n))
        new_active = Tensor(DenseLevel(ElementLevel(false, Bool[]), n))

        res = finch_activeset_ifelse_step(D, G_t, active, inf_scalar, new_dists, new_D, new_active)
        D = res.v5
        active = res.v6
        t += 1
    end
    return D, t
end

function run_standard_bf(G_t, n, max_iters, source=1)
    init_D = fill(Inf, n)
    init_D[source] = 0.0
    D = Tensor(DenseLevel(ElementLevel(0.0, Float64[]), n), init_D)

    for t in 1:max_iters
        new_dists = Tensor(DenseLevel(ElementLevel(Inf, Float64[]), n))
        new_D = Tensor(DenseLevel(ElementLevel(0.0, Float64[]), n))
        res = finch_standard_step(D, G_t, new_dists, new_D)
        D = res.v3
    end
    return D
end


# -------------------------------------------------------------
# Execution and Benchmarking
# -------------------------------------------------------------

println("\nInitializing tensors & pre-allocating graph...")
G_t = Tensor(DenseLevel(DenseLevel(ElementLevel(0.0, Float64[]), n), n), G_dense)

# Warmup
D_guard, iters = run_activeset_guarded(G_t, n, source)
D_ifelse, _ = run_activeset_ifelse(G_t, n, source)
D_std = run_standard_bf(G_t, n, iters, source)

println("Convergence: $iters iterations.")
is_exact = (D_guard == D_ifelse) && (D_guard == D_std)
println("Exact correctness verification across all methods: $is_exact")

# 1. Benchmark Active-Set with Guarded `if`
times_guard = Float64[]
for _ in 1:5
    t0 = time_ns()
    run_activeset_guarded(G_t, n, source)
    push!(times_guard, (time_ns() - t0) / 1e6)
end

# 2. Benchmark Active-Set with previous `ifelse`
times_ifelse = Float64[]
for _ in 1:5
    t0 = time_ns()
    run_activeset_ifelse(G_t, n, source)
    push!(times_ifelse, (time_ns() - t0) / 1e6)
end

# 3. Benchmark Standard Bellman-Ford
times_std = Float64[]
for _ in 1:5
    t0 = time_ns()
    run_standard_bf(G_t, n, iters, source)
    push!(times_std, (time_ns() - t0) / 1e6)
end

mean_guard = sum(times_guard) / length(times_guard)
min_guard = minimum(times_guard)
mean_ifelse = sum(times_ifelse) / length(times_ifelse)
min_ifelse = minimum(times_ifelse)
mean_std = sum(times_std) / length(times_std)
min_std = minimum(times_std)

println("\n" * "="^75)
println("Performance Results on SuiteSparse HB/bcsstk15 ($n nodes, $iters iters)")
println("="^75)
@printf("  1. Guarded `if` Active-Set (Finch):     %7.2f ms (min: %7.2f ms)\n", mean_guard, min_guard)
@printf("  2. Previous `ifelse` Active-Set (Finch):   %7.2f ms (min: %7.2f ms)\n", mean_ifelse, min_ifelse)
@printf("  3. Standard Bellman-Ford (Finch):       %7.2f ms (min: %7.2f ms)\n", mean_std, min_std)
println("-"^75)
@printf("  Speedup of Guarded `if` over `ifelse`:   %5.2fx\n", mean_ifelse / mean_guard)
@printf("  Speedup of Guarded `if` over Standard:   %5.2fx\n", mean_std / mean_guard)
println("="^75)
