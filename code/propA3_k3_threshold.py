"""Irreversible slope at k = 3 for targets on both sides of eta = 3.1e-4.

Two-action grids with no retreat (r = 0, p_adv = 0.18), optimal mechanism,
fixed and arrival-time-rescaled windows. Writes results/propA3_k3_threshold.csv,
results/propA3_k3_threshold_slopes.csv and logs/propA3_k3_threshold.log.
"""
import os, sys, time
import numpy as np, pandas as pd

PROJ = os.environ.get('LS_PROJ', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ, 'code'))
import gatelib as GL
import section6_4_three_action as T3

os.makedirs(os.path.join(PROJ, 'results'), exist_ok=True)
os.makedirs(os.path.join(PROJ, 'logs'), exist_ok=True)
LOG = open(os.path.join(PROJ, 'logs', 'propA3_k3_threshold.log'), 'w')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.write(s + '\n'); LOG.flush()

def tau(P, U, pi, k, mu):
    # copied from code/arrival_time_and_window.py (importing that module
    # re-runs its whole script, so the six lines are repeated here)
    d = GL.distances(P, U); blind = d > k
    if not blind.any(): return float('nan')
    Pb = np.einsum('sa,sat->st', pi, P); idx = np.nonzero(blind)[0]
    A = np.eye(len(idx)) - Pb[np.ix_(idx, idx)]
    t = np.linalg.solve(A, np.ones(len(idx)))
    s0 = int(np.argmax(mu))
    return float(t[list(idx).index(s0)]) if s0 in idx else float('nan')

SIZES   = [7, 9]                      # 49 and 81 states
R, P_ADV = 0.0, 0.18
KS      = [1, 2, 3]
ETAS    = [1e-3, 1e-4, 3e-5]          # 1e-3 is the paper's target; the other two are below 3.1e-4
THRESH  = {1: 3.4e-2, 2: 4.2e-3, 3: 3.1e-4}   # Section 6.8's three thresholds
FIXED   = [500, 1000, 2000, 4000]
MULTS   = [20, 40, 80, 160]
T_CAP   = 100_000

rows, summ = [], []
t_start = time.time()
for n in SIZES:
    P, U, pi = T3.grid_r(n, R, P_ADV)
    d = GL.distances(P, U); mdp = GL.compile_mdp(P, U)
    mu = np.zeros(P.shape[0]); mu[0] = 1.0
    for k in KS:
        GL.check_assumptions(P, U, d, k)
        tk = tau(P, U, pi, k, mu)
        log(f'\n[grid {n}x{n} r={R} p_adv={P_ADV} k={k}] arrival time {tk:.1f}')
        windows = {'fixed': FIXED,
                   'rescaled': [int(round(m * tk)) for m in MULTS]}
        for eta in ETAS:
            for wname, Ts in windows.items():
                lnS = []
                for T in Ts:
                    if T > T_CAP:
                        log(f'      T={T} over the cap, skipped'); lnS.append(np.nan); continue
                    t0 = time.time()
                    S = GL.required_S(P, U, pi, d, k, mu, T, eta, 'optimal', mdp=mdp)
                    sec = time.time() - t0
                    rows.append(dict(n=n, states=n*n, k=k, eta=eta, window=wname, T=T,
                                     tau=tk, T_over_tau=T/tk, S=S, seconds=sec))
                    lnS.append(np.log(S) if np.isfinite(S) else np.nan)
                lnS = np.array(lnS); lnT = np.log(np.array(Ts, float))
                ok = np.isfinite(lnS)
                last = ((lnS[-1]-lnS[-2])/(lnT[-1]-lnT[-2])
                        if ok[-1] and ok[-2] else np.nan)        # last doubling, as in Section 6.2
                fit = float(np.polyfit(lnT[ok], lnS[ok], 1)[0]) if ok.sum() >= 3 else np.nan
                below = eta < THRESH[k]
                flag = '' if Ts[0] >= 5*tk else '   << window starts below 5 tau'
                log(f'   eta={eta:<7g} [{wname:8s}] T={Ts[0]}..{Ts[-1]}  '
                    f'last-doubling {last:.4f}  four-point {fit:.4f}  pred 1.0000  '
                    f'{"below threshold" if below else "ABOVE threshold"}{flag}')
                summ.append(dict(n=n, states=n*n, k=k, eta=eta, window=wname,
                                 T_first=Ts[0], T_last=Ts[-1], tau=tk,
                                 slope_last_doubling=last, slope_four_point=fit,
                                 threshold=THRESH[k], below_threshold=below))

df = pd.DataFrame(rows); sm = pd.DataFrame(summ)
df.to_csv(os.path.join(PROJ, 'results', 'propA3_k3_threshold.csv'), index=False)
sm.to_csv(os.path.join(PROJ, 'results', 'propA3_k3_threshold_slopes.csv'), index=False)

log('\n' + '='*74)
log('SLOPE TABLE (rescaled window, last doubling)')
log('='*74)
for n in SIZES:
    for eta in ETAS:
        sub = sm[(sm.n == n) & (sm.eta == eta) & (sm.window == 'rescaled')].sort_values('k')
        log(f'  {n*n:>3} states  eta={eta:<7g} ' +
            '  '.join(f'k={r.k}: {r.slope_last_doubling:.3f}{"" if r.below_threshold else "*"}'
                      for r in sub.itertuples()))
log('  * = eta above that depth\'s threshold (hypothesis not discharged there)')
log(f'\nlongest single required_S call: {df.seconds.max():.1f}s '
    f'(n={int(df.loc[df.seconds.idxmax(), "n"])}, T={int(df.loc[df.seconds.idxmax(), "T"])})')
log(f'rows {len(df)}   elapsed {time.time()-t_start:.0f}s   saved under {PROJ}/results')
LOG.close()
