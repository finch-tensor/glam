# experiment to check the latency assocaited with sparse list and sparse byte map datastructures

# Read latencies (cntr[] += dists_prev[i,k] + dists_prev[k,j])
# for 3000
# Time taken with sparse list: 0.011298902
# Time taken with sparse byte map: 0.024630539
# for 30000
# Time taken with sparse list: 1.131187886
# Time taken with sparse byte map: 10.087899363

# Building from dense(dense)
# Time taken with sparse list: 1.09184965
# Time taken with sparse byte map: 9.80878437

# Building sp_list from dense(bm)
# Time taken with sparse list: 1.125378949

using Finch
using BenchmarkTools

function sp_list_test(G)
    dists_prev = Tensor(Dense(SparseList(Element(Inf))), G)
    cntr = Scalar(0)

    @finch begin
        for j = _
            for k = _
                if dists_prev[k,j] < Inf
                    for i = _
                        if dists_prev[i,k] < Inf
                            cntr[] += dists_prev[i,k] + dists_prev[k,j]
                        end
                    end
                end
            end
        end
    end

    return cntr
end

function sp_bm_test(G)
    dists_prev = Tensor(Dense(SparseByteMap(Element(Inf))), G)
    cntr = Scalar(0)

    @finch begin
        for j = _
            for k = _
                if dists_prev[k,j] < Inf
                    for i = _
                        if dists_prev[i,k] < Inf
                            cntr[] += dists_prev[i,k] + dists_prev[k,j]
                        end
                    end
                end
            end
        end
    end

    return cntr
end


# Ensuring that the distance between a node to itself is 0.
n = 30000
G = Tensor(Dense(Dense(Element(Inf))), n, n)
for i = 1:n
    G[i,i] = 0
    if i > 1
        G[i,i-1] = 1
    end
    if i < n
        G[i,i+1] = 1
    end
end

time = @belapsed sp_list_test($G)
println("Time taken with sparse list: $time")

time = @belapsed sp_bm_test($G)
println("Time taken with sparse byte map: $time")