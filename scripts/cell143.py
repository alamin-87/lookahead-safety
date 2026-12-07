# notebook cell 143
# two findings that decide what the paper can claim.
import sys, json, importlib, pathlib
import numpy as np, pandas as pd
pd.set_option('display.width', 200, 'display.max_rows', 120)

ROOT = pathlib.Path('.'); RES = ROOT/'results'
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))
importlib.invalidate_caches()
import gatelib as GL, section6_4_three_action as T3, lobby

# A
print('=' * 86)
print('A.  hazard ties at the minimum, by tolerance, and the ranking disagreement')
print('=' * 86)
rows = []
for n, r, p in ((9, 0.25, 0.30), (9, 0.45, 0.40), (7, 0.25, 0.30), (7, 0.45, 0.40)):
    P, U, pi = T3.grid3_r(n, r, p)[:3]
    d = GL.distances(P, U); _, inU = GL._PU_inU(P, U); mdp = GL.compile_mdp(P, U)
    for k in (2, 3):
        if (d > k).sum() == 0: continue
        h = GL.khazard(P, U, k)
        g = [s for s in np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
             if h[s].max() - h[s].min() > 0]
        if not g: continue
        # tie counts at several tolerances
        tie = {}
        for tol in (0.0, 1e-16, 1e-12, 1e-9):
            tie[tol] = sum(1 for s in g
                           if np.sort(h[s])[1] - np.sort(h[s])[0] <= tol)
        # the optimum's ranking, at a converged fixed point
        V = np.zeros(P.shape[0]); S = 1e4
        for _ in range(1500):
            Q = GL._step(V, mdp); Vn = np.einsum('sa,sa->s', pi, Q)
            for s in g:
                o = np.argsort(Q[s]); best = np.inf
                for j in range(1, P.shape[1] + 1):
                    w = np.full(P.shape[1], 1/S); w[o[:j]] = 1.0
                    best = min(best, (w*pi[s]*Q[s]).sum()/(w*pi[s]).sum())
                Vn[s] = best
            Vn[inU] = 0.0; V = Vn
        Q = GL._step(V, mdp)
        dis = [s for s in g if int(np.argmin(Q[s])) != int(np.argmin(h[s]))]
        near = [s for s in g if np.sort(h[s])[1] - np.sort(h[s])[0] <= 1e-12]
        inter = len(set(dis) & set(near))
        rows.append(dict(n=n, r=r, p=p, k=k, gated=len(g),
                         tie_exact=tie[0.0], tie_1e16=tie[1e-16],
                         tie_1e12=tie[1e-12], tie_1e9=tie[1e-9],
                         rank_disagree=len(dis),
                         disagree_that_are_near_ties=inter))
        print(f'  {n}x{n} r={r} p={p} k={k}:  gated {len(g)}   '
              f'ties exact {tie[0.0]}, <=1e-12 {tie[1e-12]}   '
              f'rank disagreements {len(dis)}, of which near-ties {inter}')
        if dis:
            s0 = dis[0]
            print(f'      example state {s0}: h = {np.round(h[s0], 18)}   '
                  f'gap = {np.sort(h[s0])[1]-np.sort(h[s0])[0]:.3e}')
ta = pd.DataFrame(rows); ta.to_csv(RES/'dichotomy'/'tie_audit.csv', index=False)
print(f'\n  wrote results/dichotomy/tie_audit.csv')
print('  If rank_disagree == disagree_that_are_near_ties everywhere, then at every')
print('  state where the hazard really discriminates the optimum agrees with it,')
print('  and the paper cannot say a different ranking attains the rate.')

# B
print('\n' + '=' * 86)
print('B.  which chain instances does Section 6.2 actually use?')
print('=' * 86)
cells = pd.read_csv(RES/'dichotomy'/'cells.csv')
ch = cells[(cells.fam.astype(str).str.contains('chain')) &
           (cells.regime == 'irreversible') & (cells.k == 1)]
col = 'slope_last' if 'slope_last' in ch.columns else 'slope'
print(f'  {len(ch)} irreversible chain cells at k=1; stored {col}:')
print(ch[['H','W','r','p',col]].sort_values(col).to_string(index=False))
print(f'\n  stored mean {ch[col].mean():.4f}   max {ch[col].max():.4f}'
      f'   at H={ch.loc[ch[col].idxmax(),"H"]:.0f}, p={ch.loc[ch[col].idxmax(),"p"]:.2f}')

print('\n  rebuilding the three extreme cells with lobby.build at the same (W,H,p):')
out = []
for _, row in ch.nsmallest(1, col).iterrows():
    out.append(row)
for _, row in ch.nlargest(2, col).iterrows():
    out.append(row)
recs = []
for row in out:
    W, H, p = int(row.W), int(row.H), float(row.p)
    P, U, pi, _ = lobby.build(W, H, 1, 0.0, p_adv=p)
    d = GL.distances(P, U); mdp = GL.compile_mdp(P, U)
    mu = np.zeros(P.shape[0]); mu[0] = 1.0
    lnS = [np.log(GL.required_S(P, U, pi, d, 1, mu, T, 1e-3, 'optimal', mdp=mdp))
           for T in (2000, 4000)]
    sl = (lnS[1]-lnS[0])/np.log(2)
    blind = d > 1; Pb = np.einsum('sa,sat->st', pi, P); idx = np.nonzero(blind)[0]
    A = np.eye(len(idx)) - Pb[np.ix_(idx, idx)]
    tau = float(np.linalg.solve(A, np.ones(len(idx)))[list(idx).index(0)])
    recs.append(dict(W=W, H=H, p=p, stored=float(row[col]), rebuilt=sl, tau=tau,
                     agrees=abs(sl-float(row[col])) < 0.01))
    print(f'    W={W} H={H} p={p:.2f}:  stored {float(row[col]):.4f}   '
          f'lobby.build {sl:.4f}   tau {tau:.0f}   '
          f'{"agrees" if recs[-1]["agrees"] else "<-- DIFFERENT BUILDER"}')
pd.DataFrame(recs).to_csv(RES/'dichotomy'/'chain_rebuild.csv', index=False)
print(f'\n  wrote results/dichotomy/chain_rebuild.csv')
print('  If these disagree, lobby.build is not the builder behind Section 6.2 and')
print('  Section 6.1\'s description of the chain family needs correcting.')
