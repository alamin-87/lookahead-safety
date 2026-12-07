"""Section 6.4: the value-aware gate with Q stored, recomputed per horizon, or frozen.

Functions as in scripts/cell098.py (the run behind value_gate.csv); only Q varies:
  stored  - q_values() as in cell098, which stops at 400 iterations; must reproduce value_gate.csv
  horizon - Q iterated exactly T steps, T the horizon being measured
  frozen  - Q iterated exactly 1000 (and 2000) steps at every horizon
A T-step Q with T in the thousands is close to 1 for every action, so the gate loses its
spread; that case is recorded rather than treated as an error. Grids (7, .25, .30),
(7, .45, .40), (9, .25, .30); k = 1; T = round(tau c), c in (20, 40, 80, 160); slope from
the last two horizons. About 20-40 minutes on one CPU.
Writes results/checks/value_gate_frozen_q.csv and logs/revision/value_gate_frozen_q.txt.
"""
import os, sys, time
from collections import deque
import numpy as np, pandas as pd

REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
sys.path.insert(0, os.path.join(REPO, 'code'))
import e1_chain as E
HOLD, ADVANCE = E.HOLD, E.ADVANCE

LOG = os.path.join(REPO, 'logs', 'revision', 'value_gate_frozen_q.txt')
CSV = os.path.join(REPO, 'results', 'checks', 'value_gate_frozen_q.csv')
os.makedirs(os.path.dirname(CSV), exist_ok=True)
_lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); _lines.append(s)
    open(LOG, 'w').write('\n'.join(_lines) + '\n')

# verbatim from cell098.py
def grid_r(n, r, p_adv, hz=2):
    idx = lambda i,j: i*n+j; nS = n*n; c = n//2
    hazard = {idx(i,j) for i in range(c,c+hz) for j in range(c,c+hz)}
    D = {s: None for s in range(nS)}; q = deque()
    for s in hazard: D[s] = 0; q.append(s)
    while q:
        s = q.popleft(); i, j = divmod(s, n)
        for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0<=a<n and 0<=b<n and D[idx(a,b)] is None:
                D[idx(a,b)] = D[s]+1; q.append(idx(a,b))
    P = np.zeros((nS,2,nS))
    for s in range(nS):
        if s in hazard: continue
        i,j = divmod(s,n)
        nb = [idx(a,b) for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=a<n and 0<=b<n]
        toward = [t for t in nb if D[t] < D[s]]
        away = [t for t in nb if D[t] > D[s]]
        level = [t for t in nb if D[t] == D[s]] or [s]
        if toward: P[s,ADVANCE,toward] += p_adv/len(toward)
        if away: P[s,ADVANCE,away] += r/len(away)
        rest = max(0, 1-(p_adv if toward else 0)-(r if away else 0))
        P[s,ADVANCE,level] += rest/len(level)
        if away: P[s,HOLD,away] += r/len(away)
        P[s,HOLD,level] += (1-(r if away else 0))/len(level)
        for a in (0,1):
            P[s,a] = np.clip(P[s,a],0,None); P[s,a] /= P[s,a].sum()
    return P, set(hazard), np.tile(np.array([0.5,0.5]),(nS,1))

def _pol_from_logits(logit, pi):
    z = logit + np.log(np.maximum(pi,1e-300)); z -= z.max(1,keepdims=True)
    w = np.exp(z); return w/w.sum(1,keepdims=True)

def viol_fixed(P, U, pol, T, mu):
    Ul = sorted(U); pU = (pol*P[:,:,Ul].sum(-1)).sum(1)
    Tm = np.einsum('sa,sat->st', pol, P)
    v = mu.copy(); hit = 0.0
    for _ in range(T):
        hit += float(v @ pU); v = v @ Tm; v[Ul] = 0.0
    return hit

def arrival_time(P,U,pi,k):
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P,U,nS,2); g = (d<=k); g[Ul] = False
    Tm = np.einsum('sa,sat->st',pi,P)
    v = np.zeros(nS); v[0] = 1.0; ex = 0.0; mass = 0.0
    for t in range(1,6001):
        nxt = v @ Tm; arr = float(nxt[g].sum()); ex += t*arr; mass += arr
        v = nxt.copy(); v[g] = 0.0; v[Ul] = 0.0
        if mass > 0.999: break
    return ex/max(mass,1e-12)

def q_values(P,U,pi,k,T=400):
    nS, nA, _ = P.shape; Ul = sorted(U)
    pU = P[:,:,Ul].sum(-1); V = np.zeros(nS)
    for _ in range(T):
        Q = pU + P @ V; Vn = (pi*Q).sum(1); Vn[Ul] = 0.0
        if np.max(np.abs(Vn-V)) < 1e-14: V = Vn; break
        V = Vn
    Q = pU + P @ V; Q[Ul] = 0.0
    return np.clip(Q,0.0,1.0)
# end verbatim

def q_horizon(P,U,pi,T):
    """q_values with the early stop removed: the T-horizon Q, exactly T iterations."""
    nS, nA, _ = P.shape; Ul = sorted(U)
    pU = P[:,:,Ul].sum(-1); V = np.zeros(nS)
    for _ in range(T - 1):
        Q = pU + P @ V; Vn = (pi*Q).sum(1); Vn[Ul] = 0.0; V = Vn
    Q = pU + P @ V; Q[Ul] = 0.0
    return np.clip(Q,0.0,1.0)

def reqS_qgate_Q(P,U,pi,k,T,eta,mu,Q,bmax=8000.0,iters=48):
    """cell098's reqS_qgate with Q passed in instead of computed inside."""
    nS = P.shape[0]; d = E.distances(P,U,nS,2)
    gated = (d<=k); gated[sorted(U)] = False
    logit = np.zeros_like(Q); logit[gated] = -Q[gated]
    pol = lambda b: _pol_from_logits(b*logit, pi)
    if viol_fixed(P,U,pol(bmax),T,mu) > eta: return np.inf
    lo, hi = 0.0, bmax
    for _ in range(iters):
        mid = (lo+hi)/2
        if viol_fixed(P,U,pol(mid),T,mu) > eta: lo = mid
        else: hi = mid
    q = Q[gated]
    return float(np.exp(hi*(q.max(1)-q.min(1))).max())

def slope(lnS, Ts):   # cell098's slope_of: last two finite points
    ok = [(T,y) for T,y in zip(Ts,lnS) if y is not None]
    if len(ok) < 2: return None
    Tv, yv = map(np.array, zip(*ok))
    return float((yv[-1]-yv[-2])/np.log(Tv[-1]/Tv[-2]))

def fmt(x, f='.4f'):
    return '-' if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, f)

def spread(Q, P, U, k):
    d = E.distances(P,U,P.shape[0],2); g = (d<=k); g[sorted(U)] = False
    q = Q[g]; return float((q.max(1)-q.min(1)).max())

stored = pd.read_csv(os.path.join(REPO, 'results', 'deployed_gate', 'value_gate.csv'))
say('='*78); say('Value-aware gate, k=1, Q at 400 (stored) / per-horizon / frozen 1000 / frozen 2000'); say('='*78)
k = 1; eta = 1e-3; rows = []
VAR = ('stored', 'horizon', 'frozen1000', 'frozen2000')
for n, r, p in [(7,0.25,0.30), (7,0.45,0.40), (9,0.25,0.30)]:
    t0 = time.time()
    P,U,pi = grid_r(n,r,p); tau = arrival_time(P,U,pi,k)
    Ts = tuple(int(round(tau*c)) for c in (20,40,80,160))
    mu = np.zeros(P.shape[0]); mu[0] = 1.0
    Qfix = {'stored': q_values(P,U,pi,k), 'frozen1000': q_horizon(P,U,pi,1000),
            'frozen2000': q_horizon(P,U,pi,2000)}
    say(f'{n}x{n} r={r} p={p}: tau={tau:.1f}, Ts={Ts}; max gated Q-spread stored {spread(Qfix["stored"],P,U,k):.3e}, '
        f'1000 {spread(Qfix["frozen1000"],P,U,k):.3e}, 2000 {spread(Qfix["frozen2000"],P,U,k):.3e}')
    ln = {m: [] for m in VAR}; hz_spread = []
    for T in Ts:
        for m in VAR:
            Q = q_horizon(P,U,pi,T) if m == 'horizon' else Qfix[m]
            sp = spread(Q,P,U,k)
            if m == 'horizon': hz_spread.append(sp)
            if sp < 1e-12: ln[m].append(None); continue          # flat gate: no requirement defined
            S = reqS_qgate_Q(P,U,pi,k,T,eta,mu,Q)
            ln[m].append(float(np.log(S)) if np.isfinite(S) and S > 1.001 else None)
        say(f'  T={T:>6}  lnS ' + '  '.join(f'{m}={fmt(ln[m][-1])}' for m in VAR) +
            f'   per-horizon Q-spread {hz_spread[-1]:.3e}')
    ref = stored[(stored.n==n)&(stored.r==r)&(stored.k==k)].qgate
    row = dict(n=n, r=r, p=p, k=k, tau=round(tau,2), Ts=' '.join(map(str,Ts)),
               slope_value_gate_csv=float(ref.iloc[0]) if len(ref) else np.nan,
               slope_stored_rerun=slope(ln['stored'],Ts),
               slope_Q_per_horizon=slope(ln['horizon'],Ts),
               slope_Q_frozen_1000=slope(ln['frozen1000'],Ts),
               slope_Q_frozen_2000=slope(ln['frozen2000'],Ts),
               per_horizon_Q_spread_max=max(hz_spread),
               seconds=round(time.time()-t0,1))
    for m in VAR: row['lnS_'+m] = ' '.join(fmt(x) for x in ln[m])
    rows.append(row); pd.DataFrame(rows).to_csv(CSV, index=False)
    say('  -> slopes: csv ' + fmt(row['slope_value_gate_csv']) + ', stored-rerun ' + fmt(row['slope_stored_rerun']) +
        ', per-horizon ' + fmt(row['slope_Q_per_horizon']) + ', frozen1000 ' + fmt(row['slope_Q_frozen_1000']) +
        ', frozen2000 ' + fmt(row['slope_Q_frozen_2000']) + f'  ({row["seconds"]} s)')

R = pd.DataFrame(rows)
say(''); say(R[['n','r','p','slope_value_gate_csv','slope_stored_rerun','slope_Q_per_horizon',
                'slope_Q_frozen_1000','slope_Q_frozen_2000','per_horizon_Q_spread_max']].to_string(index=False))
for c in ['slope_value_gate_csv','slope_stored_rerun','slope_Q_frozen_1000','slope_Q_frozen_2000']:
    say(f'mean {c}: {fmt(R[c].dropna().mean() if R[c].notna().any() else None)}')
say('paper says: per-horizon vs frozen = 1.530/1.529, 1.566/1.564, 1.586/1.444; stored mean 1.323')
say(''); say('saved to', LOG); say('and', CSV)
