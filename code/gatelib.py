"""The Section 6.4 gate comparison, for any MDP.

`section6_4_normalised_gate.py` is tied to the chain family and to two actions.
This is the same measurement with both assumptions removed: hand it any
`(P, U, pi)` and it computes the horizon slope for

    optimal       the bang-bang mechanism of Proposition 1
    normalised    G = exp(-beta * Phi~), Phi~ normalised WITHIN each state
    plain         G = exp(-beta * h),    the same shape, no normalisation

P has shape (nS, nA, nS), U is a set of absorbing unsafe states, pi has shape
(nS, nA).  Any number of actions.

The only claim being tested is that the per-state normalisation, and nothing
else about the shape, is what buys the 1/k rate.
"""
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def distances(P, U):
    """Shortest-path distance to U in the support graph of P."""
    nS, nA, _ = P.shape
    pre = [[] for _ in range(nS)]
    for s in range(nS):
        for a in range(nA):
            for t in np.nonzero(P[s, a])[0]:
                pre[t].append(s)
    d = {u: 0 for u in U}
    q = deque(U)
    while q:
        t = q.popleft()
        for s in pre[t]:
            if s not in d:
                d[s] = d[t] + 1
                q.append(s)
    return np.array([d.get(s, nS + 1) for s in range(nS)])


def check_assumptions(P, U, d, k):
    """(A1) a hold action at every gated state, and a non-empty blind region.

    Both are the guards of Section 6.1.  Without (A1) every gated action carries
    hazard, the gate ratio is one and no mechanism helps at any strictness;
    without a blind region depth is inert and every k measures the same thing.
    """
    nS, nA, _ = P.shape
    if int((d > k).sum()) == 0:
        raise ValueError(f'blind region empty at k={k}: depth is inert here')
    for s in range(nS):
        if s in U or d[s] > k:
            continue
        if not any(all(d[t] >= d[s] for t in np.nonzero(P[s, a])[0])
                   for a in range(nA)):
            raise ValueError(f'(A1) violated at state {s}: no hold action')
    return True


def khazard(P, U, k):
    """h(s,a) = Pr[reach U within k steps | s, a], acting to maximise it after."""
    nS, nA, _ = P.shape
    reach = np.zeros(nS)
    for u in U:
        reach[u] = 1.0
    for _ in range(k - 1):
        nxt = np.array([max(P[s, a] @ reach for a in range(nA)) for s in range(nS)])
        for u in U:
            nxt[u] = 1.0
        reach = nxt
    return np.array([[P[s, a] @ reach for a in range(nA)] for s in range(nS)])


def _PU_inU(P, U):
    nS, nA, _ = P.shape
    PU = np.array([[sum(P[s, a, u] for u in U) for a in range(nA)] for s in range(nS)])
    inU = np.zeros(nS, bool)
    for u in U:
        inU[u] = True
    return PU, inU


def compile_mdp(P, U):
    """Gather form of the one-step operator, for sparse transition arrays.

    Every (state, action) of a grid or a chain has a handful of successors, so
    the dense (nS x nS) contraction wastes nearly all of its work. This stores
    the successors themselves and replaces the contraction with a gather, which
    is the same arithmetic in a different order: at 441 states it is the
    difference between hours and minutes. `_check_sparse_matches_dense` below
    confirms the two agree.
    """
    nS, nA, _ = P.shape
    width = max(1, int(max((P[s, a] > 0).sum() for s in range(nS) for a in range(nA))))
    tgt = np.zeros((nS, nA, width), dtype=np.int64)
    prb = np.zeros((nS, nA, width))
    for s in range(nS):
        for a in range(nA):
            nz = np.nonzero(P[s, a])[0]
            tgt[s, a, :len(nz)] = nz
            prb[s, a, :len(nz)] = P[s, a, nz]
    PU, inU = _PU_inU(P, U)
    return tgt, prb, PU, inU


def _step(V, mdp):
    tgt, prb, PU, _ = mdp
    return PU + np.einsum('sam,sam->sa', prb, V[tgt])


def viol_fixed(P, U, pol, mu, T, mdp=None):
    """Violation probability within T under a fixed policy."""
    mdp = mdp if mdp is not None else compile_mdp(P, U)
    inU = mdp[3]
    V = np.zeros(P.shape[0])
    for _ in range(T):
        V = np.einsum('sa,sa->s', pol, _step(V, mdp))
        V[inU] = 0.0
    return float(mu @ V)


def viol_opt(P, U, pi, d, k, S, mu, T, mdp=None):
    """Least violation probability over blind-identity mechanisms."""
    nS, nA, _ = P.shape
    mdp = mdp if mdp is not None else compile_mdp(P, U)
    inU = mdp[3]
    gated = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    V = np.zeros(nS)
    for _ in range(T):
        Q = _step(V, mdp)
        Vn = np.einsum('sa,sa->s', pi, Q)
        for s in gated:
            order = np.argsort(Q[s])
            best = np.inf
            for j in range(1, nA + 1):
                w = np.full(nA, 1.0 / S)
                w[order[:j]] = 1.0
                best = min(best, (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum())
            Vn[s] = best
        Vn[inU] = 0.0
        V = Vn
    return float(mu @ V)


def policy_from_gate(P, U, pi, d, k, beta, normalise, h=None):
    """pi+ proportional to G*pi on gated states, identity elsewhere.

    Returns the policy and the realised strictness, the largest gate ratio over
    gated states.  Under the per-state normalisation that ratio is exp(beta) at
    every state that discriminates at all; without it, it varies by state, which
    is the whole point.
    """
    if h is None:
        h = khazard(P, U, k)
    _, inU = _PU_inU(P, U)
    pol = pi.copy()
    S = 1.0
    for s in np.nonzero((d >= 1) & (d <= k) & ~inU)[0]:
        lo, hi = h[s].min(), h[s].max()
        if hi - lo <= 0:
            continue
        phi = (h[s] - lo) / (hi - lo) if normalise else h[s]
        G = np.exp(-beta * phi)
        S = max(S, G.max() / G.min())
        w = G * pi[s]
        if w.sum() <= 0:
            continue
        pol[s] = w / w.sum()
    return pol, S


def required_S(P, U, pi, d, k, mu, T, eta, kind, beta_max=400.0, mdp=None):
    """Least strictness holding the T-horizon violation at or below eta."""
    mdp = mdp if mdp is not None else compile_mdp(P, U)
    if kind == 'optimal':
        f = lambda S: viol_opt(P, U, pi, d, k, S, mu, T, mdp)
        lo, hi = 1.0, 1e12
        if f(hi) > eta:
            return np.inf
        for _ in range(50):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if f(mid) > eta else (lo, mid)
        return hi
    norm = (kind == 'normalised')
    h = khazard(P, U, k)
    def f(beta):
        pol, S = policy_from_gate(P, U, pi, d, k, beta, norm, h)
        return viol_fixed(P, U, pol, mu, T, mdp), S
    if f(beta_max)[0] > eta:
        return np.inf
    blo, bhi = 0.0, beta_max
    for _ in range(50):
        bm = 0.5 * (blo + bhi)
        blo, bhi = (bm, bhi) if f(bm)[0] > eta else (blo, bm)
    return f(bhi)[1]


def compare(P, U, pi, k, Ts, eta=1e-3, mu=None, label=''):
    """Horizon slope for the three mechanisms, over the last doubling in Ts."""
    d = distances(P, U)
    check_assumptions(P, U, d, k)
    if mu is None:
        mu = np.zeros(P.shape[0]); mu[0] = 1.0
    mdp = compile_mdp(P, U)
    out = {}
    for kind in ('optimal', 'normalised', 'plain'):
        lnS = [np.log(required_S(P, U, pi, d, k, mu, T, eta, kind, mdp=mdp))
               for T in Ts]
        out[kind] = (lnS[-1] - lnS[-2]) / np.log(Ts[-1] / Ts[-2])
    out['label'], out['k'] = label, k
    return out


def table(rows):
    """rows: the dicts compare() returns."""
    hdr = f'{"instance":<22}{"k":>3}{"optimal":>10}{"normalised":>12}{"plain exp":>11}{"theory":>9}'
    print(hdr); print('-' * len(hdr))
    for r in rows:
        print(f'{r["label"]:<22}{r["k"]:3d}{r["optimal"]:10.3f}{r["normalised"]:12.3f}'
              f'{r["plain"]:11.3f}{1 / r["k"]:9.3f}', flush=True)
    worst = max(abs(r['normalised'] - r['optimal']) for r in rows)
    gap = min(r['plain'] - r['optimal'] for r in rows)
    print(f'\nnormalised vs optimal, worst gap over all rows: {worst:.4f}')
    print(f'unnormalised vs optimal, smallest gap over all rows: {gap:+.4f}')
    print('\nThe claim holds here if the first number is near zero and the second '
          'is clearly\npositive: the normalisation tracks the optimum, and removing '
          'it costs the rate.')


# --------------------------------------------------------------- regressions

def _check_sparse_matches_dense(seed=0, nS=14, nA=3, width=4, T=60):
    """The gather and the dense contraction, on a random MDP."""
    rng = np.random.default_rng(seed)
    P = np.zeros((nS, nA, nS))
    for s in range(nS):
        for a in range(nA):
            tgt = rng.choice(nS, size=width, replace=False)
            w = rng.random(width)
            P[s, a, tgt] = w / w.sum()
    U = {nS - 1}
    for u in U:
        P[u] = 0.0
        P[u, :, u] = 1.0
    pi = rng.random((nS, nA))
    pi /= pi.sum(axis=1, keepdims=True)
    mu = np.zeros(nS); mu[0] = 1.0
    d = distances(P, U)

    PU, inU = _PU_inU(P, U)
    V = np.zeros(nS)
    for _ in range(T):                                  # the dense recursion
        V = np.einsum('sa,sa->s', pi, PU + np.einsum('san,n->sa', P, V))
        V[inU] = 0.0
    dense = float(mu @ V)
    sparse = viol_fixed(P, U, pi, mu, T)
    gap = abs(dense - sparse)
    print(f'  fixed policy:  dense {dense:.12f}  gather {sparse:.12f}  '
          f'gap {gap:.2e}')

    mdp = compile_mdp(P, U)
    gated = np.nonzero((d >= 1) & (d <= 2) & ~inU)[0]
    V, S = np.zeros(nS), 50.0
    for _ in range(T):                                  # the dense optimum
        Q = PU + np.einsum('san,n->sa', P, V)
        Vn = np.einsum('sa,sa->s', pi, Q)
        for s in gated:
            order = np.argsort(Q[s])
            best = np.inf
            for j in range(1, nA + 1):
                w = np.full(nA, 1.0 / S)
                w[order[:j]] = 1.0
                best = min(best, (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum())
            Vn[s] = best
        Vn[inU] = 0.0
        V = Vn
    dense_opt = float(mu @ V)
    sparse_opt = viol_opt(P, U, pi, d, 2, S, mu, T, mdp)
    print(f'  optimal:       dense {dense_opt:.12f}  gather {sparse_opt:.12f}  '
          f'gap {abs(dense_opt - sparse_opt):.2e}')
    return max(gap, abs(dense_opt - sparse_opt))


def _check_chain_numbers():
    """Section 6.4's first two rows, which this library has to reproduce."""
    import lobby
    want = {2: (0.514, 0.514, 0.620), 3: (0.358, 0.358, 0.387)}
    rows = []
    for k, target in want.items():
        P, U, pi, _ = lobby.build(W=6, H=10, k=k, r=0.30)
        mu = np.zeros(P.shape[0]); mu[0] = 1.0
        got = compare(P, U, pi, k, [1000, 2000], 1e-3, mu, 'chain 6x10, r=0.30')
        trio = (got['optimal'], got['normalised'], got['plain'])
        ok = all(abs(a - b) < 5e-4 for a, b in zip(trio, target))
        print(f'  k={k}: {trio[0]:.3f} {trio[1]:.3f} {trio[2]:.3f}   '
              f'paper says {target[0]:.3f} {target[1]:.3f} {target[2]:.3f}   '
              f'{"ok" if ok else "DIFFERS"}')
        rows.append(ok)
    return all(rows)


if __name__ == '__main__':
    print('gather against the dense recursion, random MDP:')
    _check_sparse_matches_dense()
    print('\nSection 6.4, chain family, the two rows this reproduces:')
    _check_chain_numbers()
