"""The measurement of propA3_k3_threshold.py on the 81-state grid at k = 3.

Every solver call is appended to the CSV as it finishes, and rows already there
are skipped, so the run resumes after an interruption. Writes
results/propA3_k3_threshold_81_states.csv and logs/propA3_k3_threshold_81_states.log.
"""
import os, sys, time
import numpy as np, pandas as pd

PROJ = os.environ.get('LS_PROJ', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ, 'code'))
import gatelib as GL
import section6_4_three_action as T3

CSV = os.path.join(PROJ, 'results', 'propA3_k3_threshold_81_states.csv')
LOG = open(os.path.join(PROJ, 'logs', 'propA3_k3_threshold_81_states.log'), 'a')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.write(s + '\n'); LOG.flush()

def tau(P, U, pi, k, mu):          # as in code/arrival_time_and_window.py
    d = GL.distances(P, U); blind = d > k
    Pb = np.einsum('sa,sat->st', pi, P); idx = np.nonzero(blind)[0]
    A = np.eye(len(idx)) - Pb[np.ix_(idx, idx)]
    t = np.linalg.solve(A, np.ones(len(idx)))
    return float(t[list(idx).index(int(np.argmax(mu)))])

N, R, P_ADV, K = 9, 0.0, 0.18, 3
ETAS  = [1e-3, 1e-4]               # above and below the k=3 threshold 3.1e-4
FIXED = [500, 1000, 2000, 4000]
MULTS = [20, 40, 80, 160]

P, U, pi = T3.grid_r(N, R, P_ADV)
d = GL.distances(P, U); mdp = GL.compile_mdp(P, U)
mu = np.zeros(P.shape[0]); mu[0] = 1.0
GL.check_assumptions(P, U, d, K)
tk = tau(P, U, pi, K, mu)
log(f'\n[grid {N}x{N} r={R} p_adv={P_ADV} k={K}] arrival time {tk:.1f}   ({time.ctime()})')

done = pd.read_csv(CSV) if os.path.exists(CSV) else pd.DataFrame(
    columns=['n', 'states', 'k', 'eta', 'window', 'T', 'tau', 'S', 'seconds'])
windows = {'fixed': FIXED, 'rescaled': [int(round(m * tk)) for m in MULTS]}

for eta in ETAS:
    for wname, Ts in windows.items():
        for T in Ts:
            hit = done[(done.eta == eta) & (done.window == wname) & (done['T'] == T)]
            if len(hit):
                continue
            t0 = time.time()
            S = GL.required_S(P, U, pi, d, K, mu, T, eta, 'optimal', mdp=mdp)
            row = dict(n=N, states=N*N, k=K, eta=eta, window=wname, T=T, tau=tk,
                       S=S, seconds=time.time() - t0)
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(CSV, index=False)                     # saved after every call
            log(f'      eta={eta:g} {wname} T={T}: S={S:.6g}  ({row["seconds"]:.0f}s)')
        sub = done[(done.eta == eta) & (done.window == wname)].sort_values('T')
        lnS, lnT = np.log(sub.S.astype(float).values), np.log(sub['T'].astype(float).values)
        last = (lnS[-1] - lnS[-2]) / (lnT[-1] - lnT[-2])
        fit = float(np.polyfit(lnT, lnS, 1)[0])
        log(f'   eta={eta:<7g} [{wname:8s}] T={Ts[0]}..{Ts[-1]}  last-doubling {last:.4f}  '
            f'four-point {fit:.4f}  pred 1.0000  '
            f'{"below threshold" if eta < 3.1e-4 else "ABOVE threshold"}')

log(f'longest single required_S call: {done.seconds.astype(float).max():.0f}s')
log(f'saved {CSV}')
LOG.close()
