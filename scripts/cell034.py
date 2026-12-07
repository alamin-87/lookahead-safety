# notebook cell 34
import numpy as np, pandas as pd
from scipy.optimize import brentq
from runner import Runner
import e1_chain as E

# the wide-chain family: a chain preceded by a lobby, so the agent can
def wide_chain(H, W, r, p_adv):
    nS = H + W
    P = np.zeros((nS, 2, nS)); lobby = list(range(W)); entry = W
    for w in lobby:
        others = [x for x in lobby if x != w] or [w]
        P[w, E.HOLD, others] = 1.0/len(others)
        P[w, E.ADVANCE, entry] += p_adv
        P[w, E.ADVANCE, others] += (1-p_adv)/len(others)
    for j in range(H-1):
        i = W + j; prev = (i-1) if j > 0 else lobby[0]
        P[i, E.HOLD, i] = 1-r
        P[i, E.HOLD, prev] += r
        P[i, E.ADVANCE, i+1] = p_adv
        P[i, E.ADVANCE, i] = max(0, 1-p_adv-r)
        P[i, E.ADVANCE, prev] += r
        P[i, E.ADVANCE] /= P[i, E.ADVANCE].sum()
    P[nS-1, :, :] = 0.0
    return P, {nS-1}, np.tile(np.array([0.5, 0.5]), (nS, 1))

def m_of(P, U, pi, nS, k, T):
    d = E.distances(P, U, nS, 2)
    g = {s for s in range(nS) if s not in U and d[s] <= k}
    Tm = np.einsum('sa,sat->st', pi, P)
    v = np.zeros(nS); v[0] = 1.0; m = 0.0
    for _ in range(T):
        m += sum(v[s]*Tm[s, t] for s in range(nS) if s not in g for t in g)
        v = v @ Tm
        for u in U: v[u] = 0.0
    return m

# one cell: fit the horizon coefficient with the eta term fixed at 1/k
def measure_cell(H, W, r, p, Ts=(120,200,320,480,700), ks=(1,2,3), rho=0.5):
    P, U, pi = wide_chain(H, W, r, p); nS = P.shape[0]
    E.check_blind_region(P, U, nS, 2, max(ks))
    E.check_hold_action(P, U, nS, 2, max(ks))
    mu = np.zeros(nS); mu[0] = 1.0

    mTs = [200, 320, 480]
    ms = [m_of(P, U, pi, nS, 2, T) for T in mTs]
    if min(ms) < 1e-6:
        return dict(usable=False, why='no excursions')
    a0 = float(np.polyfit(np.log(mTs), np.log(ms), 1)[0])
    if ms[-1] < 1.02:                      # m constant => irreversible
        a0 = 0.0

    rows = []
    for k in ks:
        for T in Ts:
            if T < 4*(H-k)/rho: continue   # Thm 3 hypothesis
            e0 = E.violation_prob(P, U, pi, nS, 2, T, k, 1.0, mu)
            if not (0.01 < e0 < 0.995): continue
            for eta in (e0/30, e0/300):
                S = E.required_S(P, U, pi, nS, 2, T, k, eta, mu)
                if np.isfinite(S) and S > 1.001:
                    rows.append((T, k, eta, float(np.log(S))))
    if len(rows) < 8:
        return dict(usable=False, why=f'only {len(rows)} points', alpha0=a0)

    d = pd.DataFrame(rows, columns=['T','k','eta','lnS'])
    y = d['lnS'].values - np.log(1/d['eta'])/d['k']     # eta coefficient fixed
    X = np.column_stack([np.log(d['T']/d['k']), np.ones(len(d))])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ c
    r2 = 1 - (resid**2).sum()/max(((y-y.mean())**2).sum(), 1e-12)
    return dict(usable=True, alpha0=a0, coef=float(c[0]), const=float(c[1]),
                r2=float(r2), n=len(d), m_last=float(ms[-1]))

# sweep
configs = [dict(H=H, W=4, r=r, p=p)
           for H in (6, 8)
           for r in (0.0, 0.15, 0.3, 0.45, 0.6, 0.75)
           for p in (0.03, 0.05, 0.07, 0.10, 0.18, 0.28, 0.40)]
print(len(configs), 'configs')

run = Runner('e1_alpha')
for cfg in configs:
    with run.job(cfg) as job:
        if job.skipped: continue
        job.result = measure_cell(**cfg)

df = run.frame()
ok = df[df.usable == True].copy()
print(f"usable cells: {len(ok)}/{len(df)}   alpha0 "
      f"{ok.alpha0.min():.3f} .. {ok.alpha0.max():.3f}")

A, C = ok.alpha0.values, ok.coef.values
sl, ic = np.polyfit(A, C, 1); pr = sl*A + ic
r2 = 1 - ((C-pr)**2).sum()/((C-C.mean())**2).sum()
n = len(A)
se = np.sqrt(((C-pr)**2).sum()/(n-2) / ((A-A.mean())**2).sum())
print(f"\ncoef = {sl:.3f}(±{1.96*se:.3f}) * alpha0 + {ic:.3f}   R2={r2:.4f}  n={n}")
print(f"theory:  -1.000 * alpha0 + 1.000")

print(f"\n{'alpha0 bin':>12}{'mean coef':>11}{'1-alpha0':>10}{'cells':>7}")
ok['bin'] = pd.cut(ok.alpha0, [-.01,.05,.3,.6,.85,1.01])
for b, g in ok.groupby('bin', observed=True):
    print(f"{str(b):>12}{g.coef.mean():>11.3f}{1-g.alpha0.mean():>10.3f}{len(g):>7}")
