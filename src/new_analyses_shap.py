import itertools, numpy as np
def shapley(f, Xexp, Xbg):
    p = Xexp.shape[1]; phi = np.zeros_like(Xexp, dtype=float)
    cache = {}
    def v(S):
        if S in cache: return cache[S]
        n, b = len(Xexp), len(Xbg)
        Z = np.repeat(Xbg[None, :, :], n, 0).copy()
        for j in S: Z[:, :, j] = Xexp[:, j][:, None]
        val = f(Z.reshape(-1, p)).reshape(n, b).mean(1); cache[S] = val; return val
    from math import factorial
    for j in range(p):
        others = [k for k in range(p) if k != j]
        for size in range(p):
            for S in itertools.combinations(others, size):
                w = factorial(size) * factorial(p - size - 1) / factorial(p)
                phi[:, j] += w * (v(tuple(sorted(S + (j,)))) - v(tuple(sorted(S))))
    base = v(tuple()); full = v(tuple(range(p)))
    assert np.allclose(phi.sum(1), full - base, atol=1e-6)
    return phi

