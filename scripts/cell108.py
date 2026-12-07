# notebook cell 108
import json, pathlib
import numpy as np, pandas as pd
OUT = pathlib.Path(BASE)/'results'/'section5_and_actions'; OUT.mkdir(parents=True, exist_ok=True)

# §5.3: does gamma grow with S, and is r*lnS flat?
def kstep_hz(P, U, pi, k):
    nS, nA, _ = P.shape; Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    hz = P @ h; hz[Ul] = 0.0
    return np.clip(hz, 0.0, 1.0)

rows = []
for (n, r, p) in [(7,0.25,0.30), (7,0.45,0.40), (9,0.25,0.30)]:
    P,U,pi = grid_r(n,r,p); nS = P.shape[0]
    d = E.distances(P,U,nS,2)
    for k in (2,3):
        gated = (d<=k); gated[sorted(U)] = False
        hz = kstep_hz(P,U,pi,k)
        best = np.zeros_like(hz, dtype=bool); best[np.arange(nS), np.argmin(hz,1)] = True
        dPhi = float((hz[gated].max(1) - hz[gated].min(1)).max())
        for S in (5.0, 20.0, 100.0, 1000.0, 1e4):
            w = np.where(best, 1.0, 1.0/S); w[~gated] = 1.0
            pol = w*pi; pol /= pol.sum(1, keepdims=True)
            g = np.sort(pol[gated], axis=1)
            gamma = float((g[:,-1]-g[:,-2]).min())
            L = float(np.log(S)/max(dPhi,1e-12)); rad = gamma/(2*L)
            rows.append(dict(n=n, r=r, p=p, k=k, S=S, gamma=gamma, dPhi=dPhi,
                             L=L, radius=rad, r_lnS=rad*np.log(S)))
M = pd.DataFrame(rows); M.to_csv(OUT/'margin_vs_strictness.csv', index=False)
print('--- §5.3: gamma saturates, r*lnS converges ---')
print(M[(M.n==7)&(M.r==0.25)][['k','S','gamma','L','radius','r_lnS']]
      .to_string(index=False, float_format=lambda v: f'{v:.4f}'))

# §6.4: how often does the optimum boost more than one action?
rows = []
for (n, r, p) in [(7,0.25,0.30), (7,0.45,0.40), (9,0.25,0.30)]:
    P,U,pi = grid3_r(n,r,p); nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P,U,nS,3); pU = P[:,:,Ul].sum(-1); V = np.zeros(nS)
    for _ in range(600):
        Vn = (pi*(pU + P @ V)).sum(1); Vn[Ul] = 0.0
        if np.max(np.abs(Vn-V)) < 1e-14: V = Vn; break
        V = Vn
    Q = pU + P @ V
    for k in (2,3):
        gated = (d<=k); gated[Ul] = False
        for S in (20.0, 200.0):
            o = np.argsort(Q,1); Qs = np.take_along_axis(Q,o,1); ps = np.take_along_axis(pi,o,1)
            best = np.full(nS,np.inf); bj = np.ones(nS,int)
            for j in (1,2,3):
                w = np.full((nS,3),1.0/S); w[:,:j] = 1.0
                val = (w*ps*Qs).sum(1)/(w*ps).sum(1)
                bj = np.where(val<best, j, bj); best = np.minimum(best,val)
            c = np.bincount(bj[gated], minlength=4)[1:]
            rows.append(dict(n=n, r=r, p=p, k=k, S=S, gated=int(gated.sum()),
                             j1=int(c[0]), j2=int(c[1]), j3=int(c[2])))
A3 = pd.DataFrame(rows); A3.to_csv(OUT/'three_action_subset.csv', index=False)
tot = A3.gated.sum(); j2 = A3.j2.sum(); j3 = A3.j3.sum()
hi = A3[A3.S==200.0]
print(f'\n--- §6.4: optimal subset size on three-action grids ---')
print(A3.to_string(index=False))
print(f'\ntotal gated-state decisions: {tot};  j=2 in {j2};  j=3 in {j3};'
      f'  j>1 at S=200: {int(hi.j2.sum()+hi.j3.sum())}')

(OUT/'summary.json').write_text(json.dumps(dict(
    margin=dict(claim='gamma saturates at 1, so r = Theta(1/ln S) is exact',
                r_lnS_last_decade={f'k={k}': [float(x) for x in
                    M[(M.n==7)&(M.r==0.25)&(M.k==k)].r_lnS.tail(2)] for k in (2,3)}),
    three_action=dict(claim='the optimum boosts a single action almost everywhere, '
                            'so |A|=3 does not separate structure from optimality',
                      total_decisions=int(tot), j_eq_2=int(j2), j_eq_3=int(j3),
                      j_gt_1_at_S200=int(hi.j2.sum()+hi.j3.sum()))), indent=1))
print('\nsaved to', OUT)
