import finch
import numpy as np

xp = finch


# TODO: This for some reason does not do anything after the first iteration
# something is wrong
def floyd_warshall(G, N):
    # t = 0
    # while t < N:
    #     G = xp.lazy(G)
    #     G_ik = xp.expand_dims(G, 2)
    #     G_kj = xp.expand_dims(G, 0)
    #     G_min = xp.min(xp.add(G_ik, G_kj), axis=(1,))
    #     G = xp.compute(G_min)
    #     t = t + 1

    # return G

    t = 0
    while xp.less(t, N):
        G = xp.lazy(G)
        G = xp.compute(
            xp.min(xp.add(xp.expand_dims(G, [1]), xp.expand_dims(G, [0])), axis=(2,))
        )
        t = xp.add(t, 1)
    return G


if __name__ == "__main__":
    # input = np.array([[0, 1, np.inf], [np.inf, 0, 1], [np.inf, np.inf, 0]])
    input = np.array(
        [
            [0, 1, np.inf, np.inf],
            [np.inf, 0, 1, np.inf],
            [np.inf, np.inf, 0, 1],
            [np.inf, np.inf, np.inf, 0],
        ]
    )

    input_tns = xp.Tensor(input).to_storage(
        finch.Storage(
            finch.Dense(finch.SparseByteMap(finch.Element(finch.float64(np.inf))))
        )
    )

    result = floyd_warshall(input_tns, input.shape[0])
    print(result.todense())
