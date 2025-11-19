import finch
import numpy as np

xp = finch

def floyd_warshall(G, N):
    t = 0
    while t < N:
        G = xp.lazy(G)
        G_ik = xp.expand_dims(xp.permute_dims(G, (0, 1)), 2)
        G_kj = xp.expand_dims(xp.permute_dims(G, (1, 0)), 0)
        G_min = xp.min(xp.add(G_ik, G_kj), axis=(0,))
        G = xp.compute(xp.permute_dims(G_min, (1, 0)))
        t = t + 1

    return G


if __name__ == "__main__":
    input = np.array([[0, 1, np.inf], [np.inf, 0, 1], [np.inf, np.inf, 0]])

    input_tns = xp.Tensor(input).to_storage(
        finch.Storage(
            finch.Dense(finch.SparseByteMap(finch.Element(finch.float64(np.inf))))
        )
    )

    result = floyd_warshall(input_tns, input.shape[0])
    print(result.todense())
