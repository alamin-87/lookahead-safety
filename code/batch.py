"""Required strictness at several horizons in one backward pass.

The backward recursion after t steps is the t-horizon value, so one pass of
T_max steps gives every horizon at once; a batch axis over candidate
strictnesses gives every S at once. The crossing eta is read off by
interpolating ln(violation probability) against ln S. __main__ compares the
result with e1_chain's bisection.
"""
import numpy as np
import e1_chain as E


def curve(P, U, pi, nS, nA, k, Ts, Svals, mu):
    d = E.distances(P, U, nS, nA)
    blind = d > k
    inU = np.zeros(nS, bool)
    for u in U:
        inU[u] = True
    gated = ~blind & ~inU
    PU = np.array([[sum(P[s, a, u] for u in U) for a in range(nA)]
                   for s in range(nS)])
    B = len(Svals)
    V = np.zeros((B, nS))
    inv = (1.0 / np.asarray(Svals))[:, None, None]          # (B,1,1)
    out = {}
    want = set(Ts)
    for t in range(1, max(Ts) + 1):
        Q = PU[None] + np.einsum('san,bn->bsa', P, V)        # (B,nS,nA)
        Vn = np.einsum('sa,bsa->bs', pi, Q)
        if gated.any():
            Qg, pig = Q[:, gated, :], pi[gated]              # (B,g,nA),(g,nA)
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
            out[t] = V @ mu                                   # (B,)
    return out


def required_from_curve(Svals, probs, eta):
    """Least S with violation probability <= eta, by interpolating ln p in ln S."""
    lnS = np.log(Svals)
    idx = np.nonzero(probs <= eta)[0]
    if len(idx) == 0:
        return np.inf
    i = idx[0]
    if i == 0:
        return float(Svals[0])
    p0, p1 = probs[i - 1], probs[i]
    if not (p0 > 0 and p1 > 0):
        return float(Svals[i])
    f = (np.log(p0) - np.log(eta)) / (np.log(p0) - np.log(p1))
    return float(np.exp(lnS[i - 1] + f * (lnS[i] - lnS[i - 1])))


def chain_required(H, r, k, Ts, eta, p_adv=0.6, rho=0.5, n_grid=900, lnS_max=32.0):
    P, U, pi = E.build_chain(H, r, p_adv, rho)
    nS = H + 1
    E.check_blind_region(P, U, nS, E.N_ACTIONS, k)
    E.check_hold_action(P, U, nS, E.N_ACTIONS, k)
    mu = np.zeros(nS); mu[0] = 1.0
    Svals = np.exp(np.linspace(4.0, lnS_max, n_grid))
    cur = curve(P, U, pi, nS, E.N_ACTIONS, k, Ts, Svals, mu)
    return {T: required_from_curve(Svals, cur[T], eta) for T in Ts}


if __name__ == '__main__':
    # eta and T are chosen so every cell sits inside the ln S grid; at
    # eta=1e-2 with T in (120, 240) the requirement drops below exp(lnS_lo)
    # on the retreating chains and the interpolation returns the floor.
    ETA, TS = 1e-3, [1000, 2000]
    FLOOR = np.exp(4.0)
    print(f'agreement with e1_chain bisection at eta={ETA:g}, '
          f'T in {tuple(TS)} (relative error in S):')
    worst = 0.0
    skipped = []
    for H in (8, 10):
        for r in (0.0, 0.25):
            for k in (1, 2, 3):
                got = chain_required(H, r, k, TS, ETA)
                for T in TS:
                    ref = E.measure(H, r, k, T, ETA)['S']
                    if not np.isfinite(ref) or ref <= 1:
                        skipped.append((H, r, k, T, 'unreachable')); continue
                    if ref < FLOOR:
                        skipped.append((H, r, k, T, f'S={ref:.3g} below the grid floor'))
                        continue
                    worst = max(worst, abs(got[T] - ref) / ref)
    print(f'  worst: {worst:.2e}  (grid spacing in ln S is '
          f'{32.0/899:.4f}, so this is well inside it)')
    for H, r, k, T, why in skipped:
        print(f'  skipped H={H} r={r} k={k} T={T}: {why}')
    assert worst < 1e-3, worst
    print('  the two methods agree')
