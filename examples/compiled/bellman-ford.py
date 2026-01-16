def bellman_ford(xp, G, D, n):
    t = 0
    while xp.less(t, n):
        D = xp.min(
            xp.add(
                xp.expand_dims(xp.permute_dims(xp.lazy(D), [0]), [1]),
                xp.expand_dims(xp.permute_dims(xp.lazy(G), [0, 1]), []),
            ),
            axis=(0,),
        )
        t = xp.add(t, 1)
    return xp.compute(D)
