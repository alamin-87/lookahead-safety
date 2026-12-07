"""Same recursion as batch.curve, but using the chain's sparsity.

Each (state, action) has at most three successors, so the dense (nS x nS)
contraction is replaced by a gather over three slots.  Validated against the
dense version below.
"""
import numpy as np
import e1_chain as E


def compile_sparse(P, U, nS, nA, slots=3):
    tgt = np.zeros((nS, nA, slots), dtype=np.int64)
    prb = np.zeros((nS, nA, slots))
    for s in range(nS):
        for a in range(nA):
            nz = np.nonzero(P[s, a])[0]
            assert len(nz) <= slots, (s, a, len(nz))
            for j, t in enumerate(nz):
                tgt[s, a, j] = t
                prb[s, a, j] = P[s, a, t]
    PU = np.array([[sum(P[s, a, u] for u in U) for a in range(nA)]
                   for s in range(nS)])
    return tgt, prb, PU


def curve_sparse(P, U, pi, nS, nA, k, Ts, Svals, mu):
    d = E.distances(P, U, nS, nA)
    blind = d > k
    inU = np.zeros(nS, bool)
    for u in U:
        inU[u] = True
    gated = ~blind & ~inU
    tgt, prb, PU = compile_sparse(P, U, nS, nA)
    B = len(Svals)
    V = np.zeros((B, nS))
    inv = (1.0 / np.asarray(Svals))[:, None, None]
    flat = tgt.reshape(-1)
    out, want = {}, set(Ts)
    for t in range(1, max(Ts) + 1):
        G = V[:, flat].reshape(B, nS, nA, tgt.shape[2])
        Q = PU[None] + (G * prb[None]).sum(3)
        Vn = np.einsum('sa,bsa->bs', pi, Q)
        if gated.any():
            Qg, pig = Q[:, gated, :], pi[gated]
            order = np.argsort(Qg, axis=2)
            best = np.full(Qg.shape[:2], np.inf)
            for j in range(1, nA + 1):
                w = np.broadcast_to(inv, Qg.shape).copy()
                np.put_along_axis(w, order[..., :j], 1.0, axis=2)
                wp = w * pig[None]
                best = np.minimum(best, (wp * Qg).sum(2) / wp.sum(2))
            Vn[:, gated] = best
        Vn[:, inU] = 0.0
        V = Vn
        if t in want:
            out[t] = V @ mu
    return out


def chain_required(H, r, k, Ts, eta, p_adv=0.6, rho=0.5, n_grid=250,
                   lnS_lo=4.0, lnS_hi=22.0):
    import batch
    P, U, pi = E.build_chain(H, r, p_adv, rho)
    nS = H + 1
    E.check_blind_region(P, U, nS, E.N_ACTIONS, k)
    E.check_hold_action(P, U, nS, E.N_ACTIONS, k)
    mu = np.zeros(nS); mu[0] = 1.0
    Svals = np.exp(np.linspace(lnS_lo, lnS_hi, n_grid))
    cur = curve_sparse(P, U, pi, nS, E.N_ACTIONS, k, Ts, Svals, mu)
    return {T: batch.required_from_curve(Svals, cur[T], eta) for T in Ts}


if __name__ == '__main__':
    import batch
    worst = 0.0
    for H in (10, 30):
        for k in (1, 2, 3):
            a = chain_required(H, 0.0, k, [1000, 2000], 1e-3, n_grid=250)
            b = batch.chain_required(H, 0.0, k, [1000, 2000], 1e-3,
                                     n_grid=250, lnS_max=22.0)
            for T in (1000, 2000):
                worst = max(worst, abs(a[T] - b[T]) / b[T])
    print(f'sparse vs dense, worst relative difference: {worst:.2e}')
    assert worst < 1e-12
    print('identical')
