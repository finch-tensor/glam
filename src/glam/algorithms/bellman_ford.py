# If the algorithm does not converge in size(G, 0)
# runs then a negative weight cycle exists and return -1
bellman_ford_prgm = """
function bellman_ford_standard(G, source)
    D = Tensor(size(G, 0))
    D_old = Tensor(size(G, 0))
    P = Tensor(size(G, 0))
    D_new = Tensor(size(G, 0))
    
    D[i] = Inf
    D[source[]] = 0.0
    t[] = 0
    changed[] = false
    while t[] < size(G, 0)
        D_old[i] = D[i]
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
        t[] = t[] + 1
        changed[] or= D[i] != D_old[i]
        if not changed[]
            break
        end
    end

    # Negative cycle check
    if changed[]
        D[i] = -1
        return D, P
    end

    # Compute parents
    I = diagonal(size(G, 0))
    P[j] argmin= D[i] + where(I[i, j], Inf, G[i, j])
    P[source[]] = -1
    return D, P
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
D_old: Tensor(Dense(Element(Inf)))
P: Tensor(Dense(Element(-1)))
I: Tensor(Dense(SparseList(Element(false))))
"""

# The core program GlamExecutor(bellman_ford_prgm, optimize="active-set") runs,
# after every core pass. Its aliases are generated, so it does not parse.
bellman_ford_optimized_core = """
function bellman_ford_standard(G, source)
    #init_arg#0[] overwrite= size(G, 0)
    D = Tensor(#init_arg#0[])
    #init_arg#2[] overwrite= size(G, 0)
    P = Tensor(#init_arg#2[])
    D[i] overwrite= inf
    D[source[]] = 0.0
    t[] overwrite= 0
    changed[] overwrite= False
    #condition#4[] overwrite= lt(t[], size(G, 0))
    while #condition#4[]
        D_old[i] overwrite= D[i]
        D_new[j] min= add(D[i], G[i, j])
        D[i] min= D_new[i]
        t[] add= 1
        changed[] logical_or= ne(D[i], D_old[i])
        #condition#5[] overwrite= logical_not(changed[])
        if #condition#5[]
            break
        end
        #condition#4[] overwrite= lt(t[], size(G, 0))
        while #condition#4[]
            #active#8[i] overwrite= where(ne(D_old[i], D[i]), 0, inf)
            D_old[i] overwrite= where(ne(#active#8[i], inf), D[i], D_old[i])
            #D_new_new#9[j] min= add(where(ne(#active#8[i], inf), 0, inf), D[i], G[i, j])
            #D_new_merged#10[j] overwrite= min(D_new[j], #D_new_new#9[j])
            D_new[j] overwrite= #D_new_merged#10[j]
            D[i] min= #D_new_merged#10[i]
            t[] add= 1
            changed[] logical_or= ne(D[i], D_old[i])
            #condition#5[] overwrite= logical_not(changed[])
            if #condition#5[]
                break
            end
            #condition#4[] overwrite= lt(t[], size(G, 0))
        end
        break
    end
    if changed[]
        D[i] overwrite= -1
        return ('D', 'P')

    end
    #init_arg#7[] overwrite= size(G, 0)
    I = diagonal(#init_arg#7)
    P[j] argmin= add(D[i], where(I[i, j], inf, G[i, j]))
    P[source[]] = -1
    return ('D', 'P')

end
"""
