# notebook cell 76
# rebuild from the shards directly, so config and result keys cannot collide
recs = [v for v in rung.done().values() if v.get('status') == 'ok']
Gc = pd.DataFrame([dict(grid=r['cfg']['n'], r=r['cfg']['r'], p=r['cfg']['p'],
                        **{f'res_{k}': v for k, v in (r['result'] or {}).items()})
                   for r in recs])
Gu = Gc[Gc.res_usable == True].copy()
print(f'{len(Gu)} usable cells, grid sizes {sorted(Gu.grid.unique())}')

T_CAND = (120, 160, 200, 260, 320, 400, 480, 580, 700)   # dense, same range as the fit
rows = []
for _, x in Gu.iterrows():
    n_ = int(x.grid)
    P, U, pi = grid_r(n_, x.r, x.p); nS = P.shape[0]
    mu = np.zeros(nS); mu[0] = 1.0
    Hd = int(E.distances(P, U, nS, 2)[0])
    Tw = [T for T in T_CAND
          if T >= 4*(Hd-2)/0.5 and 0.01 < vprob(P,U,pi,T,2,1.0,mu) < 0.995]
    if len(Tw) < 3: continue
    m0 = [m_fast(P, U, pi, 2, T) for T in Tw]
    mk = [m_pol(P, U, policy_fast(P, U, pi, T, 2, 50.0), 2, T) for T in Tw]
    if min(m0) < 1e-9 or min(mk) < 1e-9: continue
    a0 = np.polyfit(np.log(Tw), np.log(m0), 1)[0]
    ak = np.polyfit(np.log(Tw), np.log(mk), 1)[0]
    rows.append(dict(grid=n_, r=x.r, p=x.p, nTw=len(Tw), Tlo=min(Tw), Thi=max(Tw),
                     a0_old=x.res_alpha0, a0_win=a0, ak_win=ak, gap=ak-a0,
                     coef=x.res_coef, se=x.res_se))
W = pd.DataFrame(rows)
print(f'{len(W)} cells with a >=3-point window\n')
print(W[['grid','r','p','nTw','Tlo','Thi','a0_old','a0_win','ak_win','gap','coef']]
      .sort_values('gap').to_string(index=False, float_format=lambda v: f'{v:.3f}'))

A, C = W.gap.values, W.coef.values
sl, ic = np.polyfit(A, C, 1, w=1/W.se.values)
pr = sl*A + ic
print(f'\ncoef vs (alpha_k - alpha_0), same window, weighted by 1/se:')
print(f'   slope {sl:.3f}   intercept {ic:+.3f}   '
      f'R2 {1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.3f}   n={len(W)}')
print('   theory: slope 1, intercept 0     chain family: 1.109, -0.011')
print(f'\nalpha_k in window: mean {W.ak_win.mean():.3f}  sd {W.ak_win.std():.3f}')
print(f'mean |a0_win - a0_old| = {np.abs(W.a0_win - W.a0_old).mean():.3f}')
