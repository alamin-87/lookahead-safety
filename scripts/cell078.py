# notebook cell 78
# 1. fix the key-collision bug in runner.frame(), permanently
rp = f'{BASE}/code/runner.py'
src = open(rp).read()
old = "            row.update(r if isinstance(r, dict) else {'result': r})"
new = ("            r = r if isinstance(r, dict) else {'result': r}\n"
       "            row.update({(f'res_{k}' if k in row else k): v for k, v in r.items()})")
if old in src:
    open(rp, 'w').write(src.replace(old, new)); print('runner.py patched')
else:
    print('patch target not found (already patched?)')
importlib.reload(runner); from runner import Runner

# 2. per-(cell, k) test: the law is stated per k, so measure it per k
T_CAND = (120, 160, 200, 260, 320, 400, 480, 580, 700)

def measure_perk(grid, r, p, k, S=50.0, rho=0.5):
    P, U, pi = grid_r(grid, r, p); nS = P.shape[0]
    mu = np.zeros(nS); mu[0] = 1.0
    Hd = int(E.distances(P, U, nS, 2)[0])
    Tw = [T for T in T_CAND
          if T >= 4*(Hd-k)/rho and 0.01 < vprob(P,U,pi,T,k,1.0,mu) < 0.995]
    if len(Tw) < 3: return dict(usable=False, why=f'window {len(Tw)}')
    pts = []
    for T in Tw:
        e0 = vprob(P, U, pi, T, k, 1.0, mu)
        for eta in (e0/30, e0/300):
            Sreq = req_S(P, U, pi, T, k, eta, mu)
            if np.isfinite(Sreq) and Sreq > 1.001: pts.append((T, eta, float(np.log(Sreq))))
    if len(pts) < 6: return dict(usable=False, why=f'{len(pts)} points')
    d_ = pd.DataFrame(pts, columns=['T','eta','lnS'])
    y = d_['lnS'].values - np.log(1/d_['eta'])/k             # eta term fixed at 1/k
    X = np.column_stack([np.log(d_['T']), np.ones(len(d_))])
    c, *_ = np.linalg.lstsq(X, y, rcond=None); res_ = y - X@c
    se = float(np.sqrt((res_**2).sum()/max(len(d_)-2,1)*np.linalg.inv(X.T@X)[0,0]))
    m0 = [m_fast(P, U, pi, k, T) for T in Tw]
    mk = [m_pol(P, U, policy_fast(P, U, pi, T, k, S), k, T) for T in Tw]
    if min(m0) < 1e-9 or min(mk) < 1e-9: return dict(usable=False, why='m=0')
    a0 = float(np.polyfit(np.log(Tw), np.log(m0), 1)[0])
    ak = float(np.polyfit(np.log(Tw), np.log(mk), 1)[0])
    return dict(usable=True, coef=float(c[0]), se=se, a0=a0, ak=ak, gap=ak-a0,
                npts=len(d_), nTw=len(Tw))

cells = Gu[['grid','r','p']].drop_duplicates().to_dict('records')
cfgs = [dict(grid=int(c['grid']), r=float(c['r']), p=float(c['p']), k=k, v=2)
        for c in cells for k in (1, 2, 3)]
print(len(cfgs), 'configs (cell x k)')
rk = Runner('e1_grid_perk')
for cfg in cfgs:
    with rk.job(cfg) as job:
        if job.skipped: continue
        job.result = measure_perk(**{a: b for a, b in cfg.items() if a != 'v'})

K = rk.frame(); K = K[K.usable == True].copy()
K['z'] = (K.coef - K.gap)/K.se
print(f'\n{len(K)} usable (cell, k) pairs')
print(f"{'k':>3}{'n':>5}{'|z|<2':>8}{'chi2/dof':>10}{'mean resid':>12}")
for k in (1, 2, 3, 'all'):
    s = K if k == 'all' else K[K.k == k]
    if len(s) == 0: continue
    print(f"{str(k):>3}{len(s):>5}{(s.z.abs()<2).mean():>7.0%}{(s.z**2).mean():>10.2f}"
          f"{(s.coef-s.gap).mean():>+12.3f}")

w = 1/K.se.values**2
X = np.column_stack([K.gap.values, np.ones(len(K))]); XtW = X.T*w
beta = np.linalg.solve(XtW@X, XtW@K.coef.values)
res = K.coef.values - X@beta; s2 = (w*res**2).sum()/(len(K)-2)
cov = s2*np.linalg.inv(XtW@X)
print(f"\nWLS per-k:  slope {beta[0]:.3f} ± {1.96*np.sqrt(cov[0,0]):.3f}   "
      f"intercept {beta[1]:+.3f} ± {1.96*np.sqrt(cov[1,1]):.3f}   (theory 1, 0)")
print("pooled-k version, for comparison:  slope 0.885 ± 0.135   intercept +0.194 ± 0.085")
