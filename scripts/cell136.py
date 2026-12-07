# notebook cell 136
# the last two things: finish the (A3) table, and store the grid arrival times the paper quotes but no CSV holds.
import sys, importlib, pathlib
import numpy as np, pandas as pd
pd.set_option('display.width', 200)

ROOT = pathlib.Path('.')
RES  = ROOT/'results'
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))
importlib.invalidate_caches()          # <-- the fix: Drive listings were cached

import gatelib as GL
import lobby, section4_trap as TR, section6_4_three_action as T3

def reset_prob(P, U, pi, k, S, ell=12):
    d = GL.distances(P, U); _, inU = GL._PU_inU(P, U)
    gated = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    pol = pi.copy()
    for s in gated:
        w = np.array([1.0/S if P[s, a, d < d[s]].sum() > 0 else 1.0
                      for a in range(P.shape[1])]) * pi[s]
        if w.sum() > 0: pol[s] = w / w.sum()
    Tm = np.einsum('sa,san->sn', pol, P); top = (d >= k); worst = 1.0
    for s in gated:
        alive = np.zeros(P.shape[0]); alive[s] = 1.0; hit = 0.0
        for _ in range(ell):
            nxt = alive @ Tm; hit += nxt[top].sum(); nxt[top] = 0.0; alive = nxt
        worst = min(worst, hit)
    return float(worst)

def base_floor(P, U, pi, k):
    d = GL.distances(P, U); _, inU = GL._PU_inU(P, U)
    g = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    return float(min(sum(pi[s,a]*P[s,a,d>d[s]].sum() for a in range(P.shape[1])) for s in g))

u = lambda o: (o[0], o[1], o[2])
FAM = ([('chain r=0.30', k, (lambda k=k: u(lobby.build(6,10,k,0.30)))) for k in (2,3)]
     + [('grid r=0.25', 2, lambda: u(T3.grid_r(7,0.25,0.30)))]
     + [('three-action grid', k, (lambda k=k: u(T3.grid3_r(9,0.25,0.30)))) for k in (2,3)]
     + [('trapping family', k, (lambda k=k: u(TR.trap_family(k=k)))) for k in (2,3)])
PUB = {('chain r=0.30',2):(0.842,0.984,0.986,0.986,0.300),
       ('chain r=0.30',3):(0.842,0.984,0.986,0.986,0.300),
       ('grid r=0.25',2): (0.883,0.967,0.968,0.968,0.250),
       ('three-action grid',2):(0.555,0.711,0.713,0.713,0.000),
       ('three-action grid',3):(0.190,0.252,0.253,0.253,0.000),
       ('trapping family',2):(0.266,0.006,0.000,0.000,0.167),
       ('trapping family',3):(0.052,0.000,0.000,0.000,0.167)}
SV = [1e1,1e3,1e5,1e7]

print('=' * 74); print('1.  (A3) reset table, all seven cells'); print('=' * 74)
rows, bad = [], 0
for name, k, build in FAM:
    P, U, pi = build()
    r = [reset_prob(P,U,pi,k,S) for S in SV]; b = base_floor(P,U,pi,k)
    rows.append(dict(family=name, k=k, ell=12,
                     **{f'reset_S1e{int(np.log10(S))}':v for S,v in zip(SV,r)},
                     ascent_floor_base=b))
    p = PUB[(name,k)]
    ok = all(abs(x-y)<1.5e-3 for x,y in zip(r,p[:4])) and abs(b-p[4])<1.5e-3
    bad += (not ok)
    print(f'  [{"PASS" if ok else "FAIL"}] {name:<20} k={k}  '
          + '  '.join(f'{v:.3f}' for v in r) + f'   b={b:.3f}')
    if not ok:
        print(f'{"":>33}paper: ' + '  '.join(f'{v:.3f}' for v in p[:4]) + f'   b={p[4]:.3f}')
pd.DataFrame(rows).to_csv(RES/'dichotomy'/'a3_reset.csv', index=False)
print(f'\n  wrote results/dichotomy/a3_reset.csv  ({len(rows)} rows, {bad} mismatches)')

print('\n' + '=' * 74)
print('2.  Grid arrival times, including the n=15 and n=21 the paper quotes')
print('=' * 74)
def tau_of(P, U, pi, k):
    d = GL.distances(P, U); blind = d > k
    if not blind.any(): return float('nan')
    Pb = np.einsum('sa,sat->st', pi, P); idx = np.nonzero(blind)[0]
    A = np.eye(len(idx)) - Pb[np.ix_(idx, idx)]
    t = np.linalg.solve(A, np.ones(len(idx)))
    return float(t[list(idx).index(0)]) if 0 in idx else float('nan')

trows = []
for n in (7, 9, 15, 21):
    for r, p, reg in ((0.00, 0.18, 'irreversible'), (0.25, 0.30, 'recoverable')):
        P, U, pi = u(T3.grid_r(n, r, p))
        for k in (1, 2, 3):
            trows.append(dict(n=n, states=n*n, r=r, p=p, k=k, regime=reg,
                              tau=tau_of(P, U, pi, k)))
td = pd.DataFrame(trows)
print(td[td.k == 1].to_string(index=False))
td.to_csv(RES/'deployed_gate'/'grid_tau.csv', index=False)
print(f'\n  wrote results/deployed_gate/grid_tau.csv  ({len(td)} rows)')
print('\n  paper quotes, at k=1: irreversible 55 / 78 / 144 at n=7,9,15')
print('                        recoverable 214 / 671 at n=7,9, and 14,482 at n=15')
chk = {(7,'irreversible'):55, (9,'irreversible'):78, (15,'irreversible'):144,
       (7,'recoverable'):214, (9,'recoverable'):671, (15,'recoverable'):14482}
for (n, reg), want in sorted(chk.items()):
    got = td[(td.n==n)&(td.regime==reg)&(td.k==1)].tau.iloc[0]
    rel = abs(got-want)/max(want,1)
    print(f'    n={n:<3} {reg:<14} csv {got:10.1f}   paper {want:<7}'
          f'  {"ok" if rel < 0.02 else "<-- MISMATCH"}')
