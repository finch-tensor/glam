using Finch

function pr_base_finch_kernel(edges, d, conv_thres)
    (n, m) = size(edges)
    @assert n == m

    G = Tensor(Dense(SparseList(Element(0.0))), edges)
    transition_mat = Tensor(Dense(SparseList(Element(0.0))), n, n)
    N_weight = Tensor(Dense(Element(0.0)), n)
    N = Tensor(Dense(Element(0.0)), n)
    pr = Tensor(Dense(Element(0.0)), n)
    pr_new = Tensor(Dense(Element(0.0)), n)
    update = Tensor(Dense(Element(0.0)), n)

    has_converged = Scalar(false)
    magnitude = Scalar(0.0)

    @finch begin
        for j = _
            for i = _
                N_weight[i] += G[i,j]
                N[i] += (G[i,j] != 0)
            end
        end
    end

    @finch begin
        for j = _
            for i = _
                transition_mat[i,j] = G[i,j] / N_weight[i]
            end
        end
    end

    @finch begin
        for i = _
            pr[i] = (N[i] != 0) * 1/N[i]
        end
    end

    while !has_converged[]
        @finch begin
            for j = _
                for i = _
                    update[i] += transition_mat[i,j] * pr[j]
                end
            end
        end

        @finch begin
            for i = _
                pr_new[i] =  (N[i] != 0) * ((1-d/N[i]) + (d * update[i]))
            end
        end

        @finch begin
            magnitude .= 0
            for i = _
                magnitude[] += (pr_new[i] - pr[i])^2
            end
        end
        
        if (magnitude[] ^ (1/2)) <= conv_thres
            has_converged[] |= true
        end

        pr, pr_new = pr_new, pr
    end

    return pr
end