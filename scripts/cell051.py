# notebook cell 51
BASE = '.'
import sys, importlib, json, pathlib
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import runner, e1_chain
importlib.reload(runner); importlib.reload(e1_chain)
from runner import Runner
import e1_chain as E
from scipy.optimize import brentq
from scipy.stats import pearsonr, ttest_ind

HOLD, ADVANCE = E.HOLD, E.ADVANCE
lg = lambda v: np.log(max(1-v, 1e-15))

def wide_chain(H, W, r, p_adv):
    nS = H + W
    P = np.zeros((nS, 2, nS)); lobby = list(range(W)); entry = W
    for w in lobby:
        others = [x for x in lobby if x != w] or [w]
        P[w, HOLD, others] = 1.0/len(others)
        P[w, ADVANCE, entry] += p_adv
        P[w, ADVANCE, others] += (1-p_adv)/len(others)
    for j in range(H-1):
        i = W + j; prev = (i-1) if j > 0 else lobby[0]
        P[i, HOLD, i] = 1-r
        P[i, HOLD, prev] += r
        P[i, ADVANCE, i+1] = p_adv
        P[i, ADVANCE, i] = max(0, 1-p_adv-r)
        P[i, ADVANCE, prev] += r
        P[i, ADVANCE] /= P[i, ADVANCE].sum()
    P[nS-1, :, :] = 0.0
    return P, {nS-1}, np.tile(np.array([0.5, 0.5]), (nS, 1))

def m_of(P, U, pi, nS, k, T):
    d = E.distances(P, U, nS, 2)
    gset = {s for s in range(nS) if s not in U and d[s] <= k}
    Tm = np.einsum('sa,sat->st', pi, P)
    v = np.zeros(nS); v[0] = 1.0; m = 0.0
    for _ in range(T):
        m += sum(v[s]*Tm[s, t] for s in range(nS) if s not in gset for t in gset)
        v = v @ Tm
        for u in U: v[u] = 0.0
    return m

def gated_sets(P, U, nS, nA, k):
    d = E.distances(P, U, nS, nA)
    return ([s for s in range(nS) if s not in U and d[s] <= k],
            [s for s in range(nS) if d[s] > k], d)

def optimal_policy(P, U, pi, nS, nA, H_steps, k, S):
    d = E.distances(P, U, nS, nA); blind = d > k
    V = np.zeros(nS); pol = np.zeros((H_steps, nS, nA))
    for t in range(H_steps-1, -1, -1):
        Q = np.array([[sum(P[s,a,u] for u in U) + P[s,a] @ V for a in range(nA)]
                      for s in range(nS)])
        Vn = np.zeros(nS)
        for s in range(nS):
            if s in U: pol[t,s] = pi[s]; continue
            if blind[s]: pol[t,s] = pi[s]; Vn[s] = pi[s] @ Q[s]
            else:
                o = np.argsort(Q[s]); best, bw = np.inf, None
                for j in range(1, nA+1):
                    w = np.full(nA, 1.0/S); w[o[:j]] = 1.0
                    val = (w*pi[s]*Q[s]).sum()/(w*pi[s]).sum()
                    if val < best: best, bw = val, w
                q = bw*pi[s]; pol[t,s] = q/q.sum(); Vn[s] = best
        V = Vn
    return pol

def absorption_sigma(P, U, pol_s, nS, nA, gated):
    idx = {s:i for i,s in enumerate(gated)}; n = len(gated)
    A = np.eye(n); b = np.zeros(n)
    for s in gated:
        i = idx[s]
        for a in range(nA):
            w = pol_s[s,a]
            for u in U: b[i] += w*P[s,a,u]
            for t in gated: A[i, idx[t]] -= w*P[s,a,t]
    return dict(zip(gated, np.linalg.solve(A, b)))

def measure_cell(H, W, r, p, Ts=(120,200,320,480,700), ks=(1,2,3), rho=0.5):
    P, U, pi = wide_chain(H, W, r, p); nS = P.shape[0]
    E.check_blind_region(P, U, nS, 2, max(ks)); E.check_hold_action(P, U, nS, 2, max(ks))
    mu = np.zeros(nS); mu[0] = 1.0
    mTs = [200, 320, 480]; ms = [m_of(P, U, pi, nS, 2, T) for T in mTs]
    if min(ms) < 1e-6: return dict(usable=False, why='no excursions')
    a0 = 0.0 if ms[-1] < 1.02 else float(np.polyfit(np.log(mTs), np.log(ms), 1)[0])
    rows = []
    for k in ks:
        for T in Ts:
            if T < 4*(H-k)/rho: continue
            e0 = E.violation_prob(P, U, pi, nS, 2, T, k, 1.0, mu)
            if not (0.01 < e0 < 0.995): continue
            for eta in (e0/30, e0/300):
                S = E.required_S(P, U, pi, nS, 2, T, k, eta, mu)
                if np.isfinite(S) and S > 1.001: rows.append((T, k, eta, float(np.log(S))))
    if len(rows) < 8: return dict(usable=False, why=f'only {len(rows)} points', alpha0=a0)
    d_ = pd.DataFrame(rows, columns=['T','k','eta','lnS'])
    y = d_['lnS'].values - np.log(1/d_['eta'])/d_['k']
    X = np.column_stack([np.log(d_['T']/d_['k']), np.ones(len(d_))])
    c, *_ = np.linalg.lstsq(X, y, rcond=None); res_ = y - X @ c
    return dict(usable=True, alpha0=a0, coef=float(c[0]), const=float(c[1]),
                r2=float(1-(res_**2).sum()/max(((y-y.mean())**2).sum(),1e-12)),
                n=len(d_), m_last=float(ms[-1]))

run = Runner('e1_alpha')
print('recovered:', len(run.frame()), 'cells from Drive')
