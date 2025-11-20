import finch


# TODO:
# Figure out a way to make sure everything does not become 0
# Figure out a way to make predefined output buffers work
def floyd_warshall(xp, G, n):
    t = 0
    active_sum = 1
    G_prev_2 = xp.permute_dims(
        xp.expand_dims(xp.permute_dims(xp.lazy(G), [0, 1]), []), [0, 1]
    )
    while xp.bitwise_and(xp.less(t, n), xp.greater(active_sum, 0)):
        G_active_2 = xp.permute_dims(
            xp.not_equal(
                xp.expand_dims(xp.permute_dims(xp.lazy(G), [0, 1]), []),
                xp.expand_dims(xp.permute_dims(xp.lazy(G_prev_2), [0, 1]), []),
            ),
            [0, 1],
        )
        G_prev_2 = xp.permute_dims(
            xp.expand_dims(xp.permute_dims(xp.lazy(G), [0, 1]), []), [0, 1]
        )
        G = xp.permute_dims(
            xp.min(
                xp.multiply(
                    xp.logical_or(
                        xp.expand_dims(
                            xp.permute_dims(xp.lazy(G_active_2), [0, 1]), [1]
                        ),
                        xp.expand_dims(
                            xp.permute_dims(xp.lazy(G_active_2), [1, 0]), [0]
                        ),
                    ),
                    xp.add(
                        xp.expand_dims(xp.permute_dims(xp.lazy(G), [0, 1]), [1]),
                        xp.expand_dims(xp.permute_dims(xp.lazy(G), [1, 0]), [0]),
                    ),
                ),
                axis=(2,),
            ),
            [0, 1],
        )
        t = xp.add(t, 1)
        active_sum = (
            xp.compute(
                xp.sum(
                    xp.expand_dims(xp.permute_dims(xp.lazy(G_active_2), [0, 1]), []),
                    axis=(0, 1),
                )
            )
            .todense()
            .item()
        )
    return xp.compute(G)


if __name__ == "__main__":
    input = [
        [0, 1, float("inf"), float("inf")],
        [float("inf"), 0, 1, float("inf")],
        [float("inf"), float("inf"), 0, 1],
        [float("inf"), float("inf"), float("inf"), 0],
    ]

    input_tns = finch.Tensor(input).to_storage(
        finch.Storage(
            finch.Dense(finch.SparseByteMap(finch.Element(finch.float64(float("inf")))))
        )
    )

    result = floyd_warshall(finch, input_tns, len(input))
    print(result.todense())
