"""Gate comparison on three-action grids (Section 6.4, Appendix E.5).

With two actions the per-state normalised gate coincides with the bang-bang rule
wherever the hazards differ. grid3_r splits the grid's moves into hold, advance
and leap (two levels closer with probability 1.6 p_adv), so the k-step hazard
orders hold < advance < leap and the two rules can differ.

    python code/section6_4_three_action.py            # gate comparison
    python code/section6_4_three_action.py --noise    # robustness of the hazard ranking
    python code/section6_4_three_action.py --check    # two actions: normalised = bang-bang
"""
import argparse
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import section6_4_grid_gate as G          # distances, khazard, viol_*, required_S

HOLD, ADVANCE, LEAP = 0, 1, 2


def _distances_grid(n, hz):
    idx = lambda i, j: i*n+j
    nS, c = n*n, n//2
    hazard = {idx(i, j) for i in range(c, c+hz) for j in range(c, c+hz)}
    D = {s: None for s in range(nS)}
    q = deque()
    for s in hazard:
        D[s] = 0; q.append(s)
    while q:
        s = q.popleft(); i, j = divmod(s, n)
        for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
            if 0 <= a < n and 0 <= b < n and D[idx(a, b)] is None:
                D[idx(a, b)] = D[s]+1; q.append(idx(a, b))
    return hazard, D


def grid3_r(n, r, p_adv, hz=2, p_jump=None):
    """The authors' own three-action grid: hold / advance / leap.

    Transcribed from the notebook cell that produced the "580 of 588" figure
    quoted in Section 6.4. `leap` moves two levels closer with probability
    p_jump = 1.6 p_adv, so the k-step hazard orders hold < advance < leap and
    `advance` is the middle action the two rules treat differently.
    """
    idx = lambda i, j: i*n+j
    nS = n*n
    if p_jump is None:
        p_jump = min(1.0, p_adv*1.6)
    hazard, D = _distances_grid(n, hz)
    P = np.zeros((nS, 3, nS))
    for s in range(nS):
        if s in hazard:
            continue
        i, j = divmod(s, n)
        nb = [idx(a, b) for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
              if 0 <= a < n and 0 <= b < n]
        toward = [t for t in nb if D[t] < D[s]]
        away = [t for t in nb if D[t] > D[s]]
        level = [t for t in nb if D[t] == D[s]] or [s]
        deeper = []
        for t in toward:
            ti, tj = divmod(t, n)
            for a, b in ((ti-1, tj), (ti+1, tj), (ti, tj-1), (ti, tj+1)):
                if 0 <= a < n and 0 <= b < n and D[idx(a, b)] < D[t]:
                    deeper.append(idx(a, b))
        deeper = list(set(deeper)) or toward
        if away:
            P[s, 0, away] += r/len(away)
        P[s, 0, level] += (1-(r if away else 0))/len(level)
        for act, (tg, pr) in ((1, (toward, p_adv)), (2, (deeper, p_jump))):
            if tg:
                P[s, act, tg] += pr/len(tg)
            if away:
                P[s, act, away] += r/len(away)
            rest = max(0, 1-(pr if tg else 0)-(r if away else 0))
            P[s, act, level] += rest/len(level)
        for act in (0, 1, 2):
            P[s, act] = np.clip(P[s, act], 0, None); P[s, act] /= P[s, act].sum()
    return P, set(hazard), np.tile(np.full(3, 1/3), (nS, 1))


def grid3_creep(n, r, p_adv, hz=2, slow=0.5):
    """A controlled variant, used only to explain the failure.

    The same grid with the third action replaced by `creep`, which advances at
    p_adv*slow. Its normalised score is then the same at every gated state, so
    the gate is exactly level-uniform and the only thing varying with `slow` is
    how hard the middle action is suppressed. That isolates one quantity.
    """
    idx = lambda i, j: i*n+j
    nS = n*n
    hazard, D = _distances_grid(n, hz)
    P = np.zeros((nS, 3, nS))
    for s in range(nS):
        if s in hazard:
            continue
        i, j = divmod(s, n)
        nb = [idx(a, b) for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
              if 0 <= a < n and 0 <= b < n]
        toward = [t for t in nb if D[t] < D[s]]
        away = [t for t in nb if D[t] > D[s]]
        level = [t for t in nb if D[t] == D[s]] or [s]

        def fill(a, p_toward):
            if toward and p_toward:
                P[s, a, toward] += p_toward/len(toward)
            if away:
                P[s, a, away] += r/len(away)
            rest = max(0.0, 1 - (p_toward if toward else 0) - (r if away else 0))
            P[s, a, level] += rest/len(level)

        fill(0, 0.0)
        fill(1, p_adv*slow)
        fill(2, p_adv)
        for a in range(3):
            P[s, a] = np.clip(P[s, a], 0, None); P[s, a] /= P[s, a].sum()
    return P, set(hazard), np.tile(np.full(3, 1/3), (nS, 1))


def grid_r(n, r, p_adv, hz=2):
    """The published two-action grid, for the --check comparison."""
    idx = lambda i, j: i*n+j
    nS = n*n
    hazard, D = _distances_grid(n, hz)
    P = np.zeros((nS, 2, nS))
    for s in range(nS):
        if s in hazard:
            continue
        i, j = divmod(s, n)
        nb = [idx(a, b) for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
              if 0 <= a < n and 0 <= b < n]
        toward = [t for t in nb if D[t] < D[s]]
        away = [t for t in nb if D[t] > D[s]]
        level = [t for t in nb if D[t] == D[s]] or [s]
        if toward: P[s, 1, toward] += p_adv/len(toward)
        if away:   P[s, 1, away] += r/len(away)
        P[s, 1, level] += max(0, 1-(p_adv if toward else 0)-(r if away else 0))/len(level)
        if away:   P[s, 0, away] += r/len(away)
        P[s, 0, level] += (1-(r if away else 0))/len(level)
        for a in (0, 1):
            P[s, a] = np.clip(P[s, a], 0, None); P[s, a] /= P[s, a].sum()
    return P, set(hazard), np.tile(np.array([0.5, 0.5]), (nS, 1))


# ------------------------------------------------------------- the mechanisms

def policy_bangbang(P, U, pi, d, k, S, h=None):
    """Level-uniform bang-bang: keep the least-hazard action, suppress the rest
    by 1/S at every gated state. The rule of Section 6.4's earlier paragraph."""
    if h is None:
        h = G.khazard(P, U, k)
    inU = G._PU_inU(P, U)[1]
    pol = pi.copy()
    for s in np.nonzero((d >= 1) & (d <= k) & ~inU)[0]:
        if h[s].max() - h[s].min() <= 0:
            continue
        w = np.full(P.shape[1], 1.0/S)
        w[np.argmin(h[s])] = 1.0
        w = w*pi[s]
        if w.sum() > 0:
            pol[s] = w/w.sum()
    return pol, S


def required_S_bb(P, U, pi, d, k, mu, T, eta, S_max=1e12, mdp=None):
    mdp = mdp if mdp is not None else G.compile_mdp(P, U)
    h = G.khazard(P, U, k)
    f = lambda S: G.viol_fixed(P, U, policy_bangbang(P, U, pi, d, k, S, h)[0],
                               mu, T, mdp)
    if f(S_max) > eta:
        return np.inf
    lo, hi = 1.0, S_max
    for _ in range(50):
        mid = np.sqrt(lo*hi)
        lo, hi = (mid, hi) if f(mid) > eta else (lo, mid)
    return hi


def slopes(P, U, pi, k, Ts, eta, mu, hnoise=None, rng=None):
    """Horizon slope for optimal, bang-bang, normalised and unnormalised."""
    d = G.distances(P, U)
    G.check_assumptions(P, U, d, k)
    mdp = G.compile_mdp(P, U)
    h_true = G.khazard(P, U, k)
    h_used = h_true
    if hnoise:
        h_used = np.clip(h_true + rng.normal(0, hnoise, h_true.shape), 0, 1)

    def req(kind, T):
        if kind == 'optimal':
            return G.required_S(P, U, pi, d, k, mu, T, eta, 'optimal', mdp=mdp)
        if kind == 'bangbang':
            return required_S_bb(P, U, pi, d, k, mu, T, eta, mdp=mdp)
        norm = kind == 'normalised'
        def f(beta):
            pol, S = G.policy_from_gate(P, U, pi, d, k, beta, norm, h_used)
            return G.viol_fixed(P, U, pol, mu, T, mdp), S
        if f(400.0)[0] > eta:
            return np.inf
        lo, hi = 0.0, 400.0
        for _ in range(50):
            m = 0.5*(lo+hi)
            lo, hi = (m, hi) if f(m)[0] > eta else (lo, m)
        return f(hi)[1]

    out = {}
    for kind in ('optimal', 'bangbang', 'normalised', 'plain'):
        lnS = [np.log(req(kind, T)) for T in Ts]
        out[kind] = ((lnS[-1]-lnS[-2])/np.log(Ts[-1]/Ts[-2])
                     if np.isfinite(lnS).all() else np.inf)
    return out


def _mu(P, U):
    d = G.distances(P, U)
    nS = P.shape[0]
    out = np.zeros(nS)
    out[int(np.argmax(np.where(d <= nS, d, -1)))] = 1.0
    return out


def check_two_actions():
    """Robustness of the hazard ranking to perturbations of the k-step hazard."""
    print('Two actions: is the normalised gate the bang-bang rule?\n')
    for n, r, p in [(7, 0.25, 0.30), (7, 0.45, 0.40), (9, 0.25, 0.30)]:
        P, U, pi = grid_r(n, r, p)
        d = G.distances(P, U)
        for k in (2, 3):
            h = G.khazard(P, U, k)
            beta = 7.0
            pn, Sn = G.policy_from_gate(P, U, pi, d, k, beta, True, h)
            pb, _ = policy_bangbang(P, U, pi, d, k, np.exp(beta), h)
            print(f'  n={n}, r={r}, p={p}, k={k}: '
                  f'max |pi_normalised - pi_bangbang| = {np.abs(pn-pb).max():.3e}, '
                  f'realised S = exp(beta) to {abs(Sn-np.exp(beta)):.1e}')
    print('\nIdentical, as R2 says. The published tables cannot separate them.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--noise', action='store_true')
    ap.add_argument('--sizes', type=int, nargs='+', default=[7, 9])
    ap.add_argument('--depths', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--horizons', type=int, nargs='+', default=[1000, 2000])
    ap.add_argument('--eta', type=float, default=1e-3)
    a = ap.parse_args()

    if a.check:
        check_two_actions()
        return

    cfgs = [(n, r, p) for n in a.sizes for r, p in [(0.25, 0.30), (0.45, 0.40)]]

    if a.noise:
        rng = np.random.default_rng(0)
        print('Normalised gate with noise added to the hazard it reads.')
        print('Normalisation divides by the per-state hazard gap, so this is '
              'where it should\nbreak if it is going to. Three seeds per cell, '
              'slope reported as mean (min, max).\n')
        hdr = f'{"instance":<22}{"k":>3}{"sigma":>9}{"normalised slope":>20}{"theory":>9}'
        print(hdr); print('-'*len(hdr))
        for n, r, p in cfgs[:2]:
            P, U, pi = grid3_r(n, r, p)
            mu = _mu(P, U)
            for k in a.depths:
                for sig in (0.0, 1e-3, 1e-2):
                    vals = []
                    for seed in range(3 if sig else 1):
                        s = slopes(P, U, pi, k, a.horizons, a.eta, mu,
                                   hnoise=sig or None,
                                   rng=np.random.default_rng(seed))
                        vals.append(s['normalised'])
                    txt = (f'{np.mean(vals):.3f}' if len(vals) == 1 else
                           f'{np.mean(vals):.3f} ({min(vals):.3f}, {max(vals):.3f})')
                    print(f'{f"{n}x{n}, r={r}, p={p}":<22}{k:>3}{sig:>9.0e}'
                          f'{txt:>20}{1/k:>9.3f}', flush=True)
        return

    print('The Section 6.1 grid with three actions (hold, advance, leap).')
    print(f'Horizon slope of ln S over T={a.horizons[0]} to {a.horizons[-1]}, '
          f'eta={a.eta:g}.\n')
    hdr = (f'{"instance":<22}{"k":>3}{"optimal":>9}{"bang-bang":>11}'
           f'{"normalised":>12}{"unnormalised":>14}{"theory":>8}')
    print(hdr); print('-'*len(hdr))
    rows = []
    for n, r, p in cfgs:
        P, U, pi = grid3_r(n, r, p)
        mu = _mu(P, U)
        for k in a.depths:
            try:
                s = slopes(P, U, pi, k, a.horizons, a.eta, mu)
            except ValueError as e:
                print(f'  {n}x{n}, r={r}, k={k}: skipped, {e}', flush=True)
                continue
            s.update(n=n, r=r, p=p, k=k)
            rows.append(s)
            print(f'{f"{n}x{n}, r={r}, p={p}":<22}{k:>3}{s["optimal"]:>9.3f}'
                  f'{s["bangbang"]:>11.3f}{s["normalised"]:>12.3f}'
                  f'{s["plain"]:>14.3f}{1/k:>8.3f}', flush=True)
    if rows:
        wn = max(abs(r['normalised']-r['optimal']) for r in rows)
        wb = max(abs(r['bangbang']-r['optimal']) for r in rows)
        gp = min(r['plain']-r['optimal'] for r in rows)
        print(f'\nnormalised vs optimal, worst gap:   {wn:.4f}')
        print(f'bang-bang  vs optimal, worst gap:   {wb:.4f}')
        print(f'unnormalised vs optimal, smallest gap: {gp:+.4f}')
        print('\nWith three actions the normalised gate and the bang-bang rule '
              'are different\nmechanisms, so these two columns are a '
              'measurement rather than an identity.')


if __name__ == '__main__':
    main()
