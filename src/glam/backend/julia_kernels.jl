# Julia kernels the GLAM backend runs outside of Finch kernels.

# Transpose a Dense(SparseList) matrix by counting sort: count the entries of
# each column, which become the rows of the transpose, take the prefix sum of
# the counts as the positions where the rows start, then scatter each entry
# to the next free position of its row. Rows are visited in order, so each
# row of the transpose is sorted. The ptr and idx vectors are 0-based in a
# PlusOneVector, as the kernels take them.
function glam_transpose(A)
    sl = A.lvl.lvl
    n = A.lvl.shape
    m = sl.shape
    ptr = sl.ptr
    idx = sl.idx
    val = sl.lvl.val
    nnz = ptr[n + 1] - 1
    next = zeros(Int, m + 1)
    @inbounds for q in 1:nnz
        next[idx[q] + 1] += 1
    end
    next[1] = 1
    @inbounds for c in 1:m
        next[c + 1] += next[c]
    end
    tptr = next .- 1
    tidx = Vector{Int}(undef, nnz)
    tval = similar(val, nnz)
    @inbounds for r in 1:n
        for q in ptr[r]:(ptr[r + 1] - 1)
            c = idx[q]
            p = next[c]
            next[c] = p + 1
            tidx[p] = r - 1
            tval[p] = val[q]
        end
    end
    lvl = Finch.ElementLevel(Finch.fill_value(A), tval)
    lvl = Finch.SparseListLevel(
        lvl, n, Finch.PlusOneVector(tptr), Finch.PlusOneVector(tidx)
    )
    return Finch.Tensor(Finch.DenseLevel(lvl, m))
end
