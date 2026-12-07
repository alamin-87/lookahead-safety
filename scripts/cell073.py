# notebook cell 73
def measure_grid(n, r, p, hz=2, Ts=(120,200,320,480,700), ks=(1,2,3), rho=0.5):
    P, U, pi = grid_r(n, r, p, hz); nS = P.shape[0]
    E.check_blind_region(P, U, nS, 2, max(ks)); E.check_hold_action(P, U, nS, 2, max(ks))
    mu = np.zeros(nS); mu[0] = 1.0
    mTs = [200, 320, 480]; ms = [m_fast(P, U, pi, 2, T) for T in mTs]
    if min(ms) < 1e-6: return dict(usable=False, why='no excursions')
    if m_fast(P, U, pi, 2, 1500) < 0.999: return dict(usable=False, why='m<1 at T=1500')
    a0 = 0.0 if (ms[-1] > 0.95 and ms[-1]/ms[-2] < 1.02) \
         else float(np.polyfit(np.log(mTs), np.log(ms), 1)[0])
    Hd = int(E.distances(P, U, nS, 2)[0])
    rows = []
    for k in ks:
        for T in Ts:
            if T < 4*(Hd-k)/rho: continue
            e0 = vprob(P, U, pi, T, k, 1.0, mu)
            if not (0.01 < e0 < 0.995): continue
            for eta in (e0/30, e0/300):
                S = req_S(P, U, pi, T, k, eta, mu)
                if np.isfinite(S) and S > 1.001: rows.append((T, k, eta, float(np.log(S))))
    if len(rows) < 18: return dict(usable=False, why=f'{len(rows)} points', alpha0=a0)
    d_ = pd.DataFrame(rows, columns=['T','k','eta','lnS'])
    y = d_['lnS'].values - np.log(1/d_['eta'])/d_['k']
    X = np.column_stack([np.log(d_['T']/d_['k']), np.ones(len(d_))])
    c, *_ = np.linalg.lstsq(X, y, rcond=None); res_ = y - X@c
    se = float(np.sqrt((res_**2).sum()/(len(d_)-2)*np.linalg.inv(X.T@X)[0,0]))
    return dict(usable=True, alpha0=a0, coef=float(c[0]), se=se, n=len(d_))

cfgs = [dict(n=n, r=r, p=p, v=2) for n in (7,9)
        for r in (0.0,0.05,0.10,0.15,0.25,0.35,0.45,0.55)
        for p in (0.12,0.18,0.25,0.30,0.40)]
rung = Runner('e1_grid')
for cfg in cfgs:
    with rung.job(cfg) as job:
        if job.skipped: continue
        job.result = measure_grid(**{k:v for k,v in cfg.items() if k != 'v'})

G = rung.frame(); Gok = G[G.usable == True]
print(f'\nusable {len(Gok)}/{len(G)}   alpha0 {Gok.alpha0.min():.3f}..{Gok.alpha0.max():.3f}')
print(f'  alpha0<=0.05: {int((Gok.alpha0<=0.05).sum())}   '
      f'alpha0>=0.90: {int((Gok.alpha0>=0.90).sum())}   failures: {len(rung.failures())}')
