using Finch
using BenchmarkTools

function dense_test(G)
    dists_prev = Tensor(Dense(Dense(Element(Inf))), G)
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
                # if dists_prev[k,j] < Inf
                    for i = _
                        # if dists_prev[i,k] < Inf
                            cntr[] += dists_prev[i,k] + dists_prev[k,j]
                        # end
                    end
                # end
            end
        end
    end

    return cntr
end

n = 1000
G = Tensor(Dense(Dense(Element(Inf))), n, n)

# for i = 1:n
#     cntr = 0
#     for j = 1:n
#         G[i,j] = cntr
#         cntr += 1
#     end
# end

for i = 1:n
    cntr = 0
    for j = 1:n
        if (i*n+j)%3 == 0
            G[i,j] = cntr
            cntr += 1
        end
    end
end

time = @belapsed dense_test($G)
println("Time taken with dense list: $time")

time = @belapsed sp_bm_test($G)
println("Time taken with sparse byte map: $time")