def floyd_warshall(xp, G, n):
    t = 0
    while xp.less(t, n):
        G = xp.permute_dims(
            xp.min(
                xp.add(
                    xp.expand_dims(xp.permute_dims(xp.lazy(G), [0, 1]), [1]),
                    xp.expand_dims(xp.permute_dims(xp.lazy(G), [1, 0]), [0]),
                ),
                axis=(2,),
            ),
            [0, 1],
        )
        t = xp.add(t, 1)
    return xp.compute(G)
