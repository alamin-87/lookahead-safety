# notebook cell 81
T_ABS = (500, 1000, 2000, 4000)
ETA   = 1e-3

def req_S2(P, U, pi, T, k, eta, mu, hi=1e14, iters=30):
    if vprob(P,U,pi,T,k,hi,mu) > eta: return np.inf
    if vprob(P,U,pi,T,k,1.0,mu) <= eta: return 1.0
    lo = 1.0
    for _ in range(iters):
        mid = np.sqrt(lo*hi)
        if vprob(P,U,pi,T,k,mid,mu) > eta: lo = mid
        else: hi = mid
    return hi

def abs_core(P, U, pi, k):
    nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    lnS = []
    for T in T_ABS:
        S = req_S2(P, U, pi, T, k, ETA, mu)
        lnS.append(float(np.log(S)) if np.isfinite(S) else None)
    ok = [(T, y) for T, y in zip(T_ABS, lnS) if y is not None and y > 1e-3]
    if len(ok) < 3: return dict(usable=False, why=f'{len(ok)} usable T', lnS=lnS)
    Ts, ys = map(np.array, zip(*ok))
    slope_all  = float(np.polyfit(np.log(Ts), ys, 1)[0])
    slope_last = float((ys[-1]-ys[-2])/np.log(Ts[-1]/Ts[-2]))     # most asymptotic
    S5 = req_S2(P, U, pi, T_ABS[-1], k, ETA/100, mu)               # eta coefficient
    eta_coef = float((np.log(S5)-ys[-1])/np.log(100)) if np.isfinite(S5) else None
    return dict(usable=True, lnS=lnS, slope_all=slope_all,
                slope_last=slope_last, eta_coef=eta_coef)

# cells: every chain cell (supplies irreversible r=0) + grid cells, incl.
chain_c = [dict(fam='chain', H=int(c['H']), W=int(c['W']), r=float(c['r']), p=float(c['p']))
           for c in chain_cells]
rng = np.random.default_rng(0)
g_all = Gu[['grid','r','p']].drop_duplicates().values
g_pick = g_all[rng.choice(len(g_all), 20, replace=False)]
grid_c = [dict(fam='grid', grid=int(g), r=float(r_), p=float(p_)) for g, r_, p_ in g_pick]
grid_c += [dict(fam='grid', grid=g, r=0.0, p=p_) for g in (7, 9) for p_ in (0.12, 0.18, 0.25)]

cfgs = [dict(**c, k=k, v=3) for c in chain_c + grid_c for k in (1, 2, 3)]
print(len(cfgs), 'configs')
ra = Runner('e1_absolute')
for cfg in cfgs:
    with ra.job(cfg) as job:
        if job.skipped: continue
        if cfg['fam'] == 'chain': P, U, pi = wide_chain(cfg['H'], cfg['W'], cfg['r'], cfg['p'])
        else:                     P, U, pi = grid_r(cfg['grid'], cfg['r'], cfg['p'])
        job.result = abs_core(P, U, pi, cfg['k'])

A = ra.frame(); A = A[A.usable == True].copy()
A['irrev'] = A.r == 0.0                      # structural: no path back
A['pred']  = np.where(A.irrev, 1.0, 1.0/A.k)

def boot(x, n=2000):
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])

print(f"\n{'k':>3}{'regime':>8}{'fam':>7}{'n':>5}{'slope_last':>12}{'95% boot':>18}"
      f"{'pred':>7}{'eta_coef':>10}{'1/k':>6}")
for k in (1, 2, 3):
    for irr in (True, False):
        for fam in ('chain', 'grid'):
            s = A[(A.k == k) & (A.irrev == irr) & (A.fam == fam)]
            if len(s) < 2: continue
            lo_, hi_ = boot(s.slope_last.values)
            ec = s.eta_coef.dropna().mean()
            print(f"{k:>3}{'irrev' if irr else 'recov':>8}{fam:>7}{len(s):>5}"
                  f"{s.slope_last.mean():>12.3f}   [{lo_:.3f}, {hi_:.3f}]"
                  f"{(1.0 if irr else 1/k):>7.3f}{ec:>10.3f}{1/k:>6.3f}")
