"""Does a per-state normalised gate attain the 1/k rate?

Section 6.4 says the 1/k rate needs the gate to spend the same suppression ratio
at every level of the gated region, and that smooth gates fail because a scalar
score is steep near the boundary and flat inside.  Normalising the score WITHIN
each state removes exactly that: with

    Phi~(s,a) = (h(s,a) - min_b h(s,b)) / (max_b h(s,b) - min_b h(s,b)),
    G(s,a)    = exp(-beta * Phi~(s,a)),

the gate ratio is exp(beta) at every gated state, so the profile is flat by
construction, and the gate is differentiable in beta and a function of the
k-step hazard alone, so it satisfies Definition 1(ii).

This measures the horizon slope for three mechanisms on the same instances:
the optimal bang-bang mechanism, the normalised gate, and the same exponential
shape without the per-state normalisation.
"""
import numpy as np
import lobby
from lobby import HOLD, ADV, NA


def viol_fixed(P, U, pol, mu, T):
    """Violation probability within T under a fixed (state, action) policy."""
    nS = P.shape[0]
    PU = np.array([[sum(P[s, a, u] for u in U) for a in range(NA)] for s in range(nS)])
    V = np.zeros(nS)
    inU = np.zeros(nS, bool)
    for u in U:
        inU[u] = True
    for _ in range(T):
        Q = PU + np.einsum('san,n->sa', P, V)
        Vn = np.einsum('sa,sa->s', pol, Q)
        Vn[inU] = 0.0
        V = Vn
    return float(mu @ V)


def viol_opt(P, U, pi, d, k, S, mu, T):
    """Least violation probability over blind-identity mechanisms (Proposition 1)."""
    nS = P.shape[0]
    PU = np.array([[sum(P[s, a, u] for u in U) for a in range(NA)] for s in range(nS)])
    gated = (d >= 1) & (d <= k)
    inU = np.zeros(nS, bool)
    for u in U:
        inU[u] = True
    V = np.zeros(nS)
    for _ in range(T):
        Q = PU + np.einsum('san,n->sa', P, V)
        Vn = np.einsum('sa,sa->s', pi, Q)
        for s in np.nonzero(gated)[0]:
            order = np.argsort(Q[s])
            best = np.inf
            for j in range(1, NA + 1):
                w = np.full(NA, 1.0 / S)
                w[order[:j]] = 1.0
                best = min(best, (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum())
            Vn[s] = best
        Vn[inU] = 0.0
        V = Vn
    return float(mu @ V)


def policy_from_gate(P, U, pi, d, k, beta, normalise):
    """pi+ proportional to G*pi on gated states, identity elsewhere.

    Returns the policy and the realised strictness, the largest gate ratio over
    gated states.  For the normalised gate that ratio is exp(beta) at every
    state with any discrimination to make; for the unnormalised one it varies.
    """
    nS = P.shape[0]
    h = lobby.khazard(P, U, k, nS)
    pol = pi.copy()
    S = 1.0
    for s in np.nonzero((d >= 1) & (d <= k))[0]:
        lo, hi = h[s].min(), h[s].max()
        if hi - lo <= 0:
            continue
        phi = (h[s] - lo) / (hi - lo) if normalise else h[s]
        G = np.exp(-beta * phi)
        S = max(S, G.max() / G.min())
        w = G * pi[s]
        pol[s] = w / w.sum()
    return pol, S


def required_S(P, U, pi, d, k, mu, T, eta, kind):
    """Least strictness holding the T-horizon violation at or below eta."""
    if kind == 'optimal':
        f = lambda S: viol_opt(P, U, pi, d, k, S, mu, T)
        lo, hi = 1.0, 1e12
        if f(hi) > eta:
            return np.inf
        for _ in range(50):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if f(mid) > eta else (lo, mid)
        return hi
    norm = (kind == 'normalised')
    def f(beta):
        pol, S = policy_from_gate(P, U, pi, d, k, beta, norm)
        return viol_fixed(P, U, pol, mu, T), S
    blo, bhi = 0.0, 300.0
    if f(bhi)[0] > eta:
        return np.inf
    for _ in range(50):
        bm = 0.5 * (blo + bhi)
        blo, bhi = (bm, bhi) if f(bm)[0] > eta else (blo, bm)
    return f(bhi)[1]


def run(W=6, H=10, r=0.30, Ts=(500, 1000, 2000, 4000), eta=1e-3):
    print(f'lobby chain  W={W} H={H} r={r}  eta={eta:g}\n')
    print(f'{"k":>2}{"optimal":>12}{"normalised":>14}{"exponential":>14}{"theory":>9}')
    print('-' * 51)
    for k in (1, 2, 3):
        P, U, pi, d = lobby.build(W, H, k, r)
        mu = np.zeros(P.shape[0]); mu[0] = 1.0
        out = []
        for kind in ('optimal', 'normalised', 'plain'):
            lnS = [np.log(required_S(P, U, pi, d, k, mu, T, eta, kind)) for T in Ts]
            out.append((lnS[-1] - lnS[-2]) / np.log(2))
        print(f'{k:2d}' + ''.join(f'{x:12.3f}  ' for x in out) + f'{1/k:9.3f}')


if __name__ == '__main__':
    run()
