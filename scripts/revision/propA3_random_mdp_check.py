"""Numerical check of Proposition A.3 (Appendix A.5) on random monotone MDPs.

For every mechanism of strictness S that is the identity before the first gated time
sigma, with integer t0 >= max(k, 2), qhat t0 <= S and 1 - delta = Pr_base[sigma <= T - t0],
    Pr[violation within T] >= (1 - delta) e^-2 (qhat t0 / (k S))^k.
The left side is taken at its minimum over blind-identity mechanisms (Proposition 1's
recursion), so a pass covers every mechanism in the class. Instances: levels 0..L
(0 absorbing), several states per level, 2 or 3 actions, transitions to the same level
or one below, one non-descending hold action per gated state; exact dynamic programming,
seeded draws. Writes results/propA3_check.csv and logs/revision/propA3_random_mdp_check.log.
"""
import os, sys, time, math
import numpy as np, pandas as pd

PROJ = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
os.makedirs(os.path.join(PROJ, 'results'), exist_ok=True)
os.makedirs(os.path.join(PROJ, 'logs', 'revision'), exist_ok=True)
LOG = open(os.path.join(PROJ, 'logs', 'revision', 'propA3_random_mdp_check.log'), 'w')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()

rng = np.random.default_rng(20261117)

def random_monotone(L, per_level, nA):
    """States: level 0 is U (one sink). Returns P, U, pi, level, start."""
    lev = [0] + [j for j in range(1, L + 1) for _ in range(per_level)]
    nS = len(lev); lev = np.array(lev)
    by = {j: np.nonzero(lev == j)[0] for j in range(L + 1)}
    P = np.zeros((nS, nA, nS))
    for s in range(1, nS):
        j = lev[s]; same, below = by[j], by[j - 1]
        for a in range(nA):
            if a == 0:                                   # hold: never descends
                w = rng.random(len(same)); P[s, a, same] = w / w.sum()
            else:
                pd_ = rng.uniform(0.05, 0.9)             # descent probability
                wb = rng.random(len(below)); ws = rng.random(len(same))
                P[s, a, below] = pd_ * wb / wb.sum()
                P[s, a, same] = (1 - pd_) * ws / ws.sum()
    pi = rng.dirichlet(np.ones(nA), size=nS)
    pi = 0.8 * pi + 0.2 / nA                             # full support
    mu = np.zeros(nS); mu[by[L][0]] = 1.0
    return P, {0}, pi, lev, mu

def distances(P, U):
    nS = P.shape[0]; d = np.full(nS, 10**6); d[list(U)] = 0
    A = P.sum(1) > 0; changed = True
    while changed:
        changed = False
        for s in range(nS):
            if d[s] == 0: continue
            nb = np.nonzero(A[s])[0]
            if len(nb):
                v = d[nb].min() + 1
                if v < d[s]: d[s] = v; changed = True
    return d

def min_violation(P, U, pi, k, S, mu, T):
    """Least T-horizon violation over blind-identity mechanisms of strictness S
    (Proposition 1's recursion: identity on B_k, best boosted prefix at gated states)."""
    nS, nA, _ = P.shape; d = distances(P, U)
    inU = np.zeros(nS, bool); inU[list(U)] = True
    blind = (d > k) & ~inU; gated = (d >= 1) & (d <= k) & ~inU
    PU = P[:, :, list(U)].sum(-1); V = np.zeros(nS)
    for _ in range(T):
        Q = PU + P @ V
        Vn = np.zeros(nS)
        Vn[blind] = (pi[blind] * Q[blind]).sum(1)
        for s in np.nonzero(gated)[0]:
            o = np.argsort(Q[s]); best = np.inf
            for j in range(1, nA + 1):
                w = np.full(nA, 1.0 / S); w[o[:j]] = 1.0
                best = min(best, (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum())
            Vn[s] = best
        V = Vn
    return float(mu @ V), d

def qhat_of(P, pi, d, k):
    """(A2): zeta = least descent probability of a descending action at a gated
    state; q = least base mass on actions descending with prob >= zeta."""
    nS, nA, _ = P.shape; zs, qs = [], []
    for s in range(nS):
        if not (1 <= d[s] <= k): continue
        down = [P[s, a, d < d[s]].sum() for a in range(nA)]
        zs += [x for x in down if x > 0]
    zeta = min(zs)
    for s in range(nS):
        if not (1 <= d[s] <= k): continue
        qs.append(sum(pi[s, a] for a in range(nA) if P[s, a, d < d[s]].sum() >= zeta - 1e-15))
    return zeta * min(qs)

def arrival_by(P, pi, d, k, mu, horizon):
    """Pr_base[sigma <= horizon], sigma = first time with 1 <= d <= k."""
    nS = P.shape[0]; gated = (d >= 1) & (d <= k)
    Pb = np.einsum('sa,sat->st', pi, P); x = mu.copy(); hit = x[gated].sum(); x[gated] = 0
    for _ in range(horizon):
        x = x @ Pb; hit += x[gated].sum(); x[gated] = 0
    return hit

rows = []; worst = np.inf; fails = 0; t_start = time.time()
for inst in range(40):
    L = int(rng.integers(4, 8)); per = int(rng.integers(1, 4)); nA = int(rng.integers(2, 4))
    P, U, pi, lev, mu = random_monotone(L, per, nA)
    d = distances(P, U)
    assert all(P[s, a, d > d[s]].sum() == 0 for s in range(1, P.shape[0]) for a in range(nA)), 'not monotone'
    for k in (1, 2, 3):
        if k >= L: continue
        qh = qhat_of(P, pi, d, k)
        for T in (20, 40, 80):
            for t0 in sorted({max(k, 2), max(k, 2) + 2, T // 4, T // 2}):
                if t0 < max(k, 2) or t0 > T: continue
                one_minus_delta = arrival_by(P, pi, d, k, mu, T - t0)
                if one_minus_delta <= 0: continue
                for S in (qh * t0, 2 * qh * t0, 10 * qh * t0, 100 * qh * t0):
                    S = max(S, 1.0)
                    if qh * t0 > S + 1e-12: continue
                    v, _ = min_violation(P, U, pi, k, S, mu, T)
                    bound = one_minus_delta * math.exp(-2) * (qh * t0 / (k * S)) ** k
                    ratio = v / bound if bound > 0 else np.inf
                    ok = v >= bound * (1 - 1e-9)
                    fails += (not ok); worst = min(worst, ratio)
                    rows.append(dict(inst=inst, L=L, per_level=per, nA=nA, k=k, T=T, t0=t0,
                                     S=S, qhat=qh, one_minus_delta=one_minus_delta,
                                     min_violation=v, bound=bound, ratio=ratio, ok=ok))
    log(f'instance {inst:2d}: L={L} per_level={per} nA={nA}  checks so far {len(rows)}  '
        f'fails {fails}  min ratio {worst:.3f}')

df = pd.DataFrame(rows)
df.to_csv(os.path.join(PROJ, 'results', 'propA3_check.csv'), index=False)
log('\n' + '=' * 70)
log(f'PROPOSITION A.3 CHECK: {len(df)} checks on 40 random monotone MDPs, '
    f'{int((~df.ok).sum())} failures, smallest violation/bound ratio {df.ratio.min():.3f}')
log(f'thresholds (1-delta) e^-2 k^-k at delta=0: ' +
    ', '.join(f'k={k}: {math.exp(-2) / k**k:.4g}' for k in (1, 2, 3)))
log(f'elapsed {time.time() - t_start:.0f}s')
LOG.close()
