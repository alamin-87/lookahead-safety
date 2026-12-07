# notebook cell 71
from collections import deque
import shutil

def grid_r(n, r, p_adv, hz=2):
    """v2: the hz x hz interior block IS the unsafe set (no separate sink)."""
    idx = lambda i, j: i*n + j
    nS = n*n; c = n//2
    hazard = {idx(i, j) for i in range(c, c+hz) for j in range(c, c+hz)}
    D = {s: None for s in range(nS)}; q = deque()
    for s in hazard: D[s] = 0; q.append(s)
    while q:
        s = q.popleft(); i, j = divmod(s, n)
        for a, b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0 <= a < n and 0 <= b < n and D[idx(a,b)] is None:
                D[idx(a,b)] = D[s]+1; q.append(idx(a,b))
    P = np.zeros((nS, 2, nS))
    for s in range(nS):
        if s in hazard: continue                     # absorbing: mass leaves
        i, j = divmod(s, n)
        nb = [idx(a,b) for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1))
              if 0 <= a < n and 0 <= b < n]
        toward = [t for t in nb if D[t] < D[s]]
        away   = [t for t in nb if D[t] > D[s]]
        level  = [t for t in nb if D[t] == D[s]] or [s]
        if toward: P[s, ADVANCE, toward] += p_adv/len(toward)
        if away:   P[s, ADVANCE, away]   += r/len(away)
        rest = max(0, 1 - (p_adv if toward else 0) - (r if away else 0))
        P[s, ADVANCE, level] += rest/len(level)
        if away: P[s, HOLD, away] += r/len(away)
        P[s, HOLD, level] += (1-(r if away else 0))/len(level)
        for a in (0,1):
            P[s,a] = np.clip(P[s,a],0,None); P[s,a] /= P[s,a].sum()
    return P, set(hazard), np.tile(np.array([0.5,0.5]), (nS,1))

# verify THIS version before touching the store
for n in (7, 9):
    P,U,pi = grid_r(n, 0.3, 0.3); nS = P.shape[0]
    c = n//2; hz = {c*n+c, c*n+c+1, (c+1)*n+c, (c+1)*n+c+1}
    assert U == hz, f'hazard set wrong for n={n}'
    E.check_hold_action(P,U,nS,2,3)
    print(f'n={n}: U={sorted(U)}  (A1) ok at k=3  -> v2 loaded')

# wipe the mixed-version store completely
store = pathlib.Path(BASE)/'results'/'e1_grid'
if store.exists(): shutil.rmtree(store)
print('store wiped')

# version tag in the config, so a future code change can never mix with this
cfgs = [dict(n=n, r=r, p=p, v=2) for n in (7,9)
        for r in (0.0,0.05,0.10,0.15,0.25,0.35,0.45,0.55)
        for p in (0.12,0.18,0.25,0.30,0.40)]
rung = Runner('e1_grid')
for cfg in cfgs:
    with rung.job(cfg) as job:
        if job.skipped: continue
        c_ = {k:v for k,v in cfg.items() if k != 'v'}
        job.result = measure_grid(**c_)

G = rung.frame(); Gok = G[G.usable == True]
print(f'\nusable {len(Gok)}/{len(G)}   alpha0 {Gok.alpha0.min():.3f}..{Gok.alpha0.max():.3f}')
print(f'  alpha0<=0.05: {int((Gok.alpha0<=0.05).sum())}   '
      f'alpha0>=0.90: {int((Gok.alpha0>=0.90).sum())}')
print(f'  failures: {len(rung.failures())}')
print(G[G.usable != True]['why'].value_counts().to_string() if 'why' in G else '')
