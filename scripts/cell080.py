# notebook cell 80
# 1. save the grid result
RESg = pathlib.Path(BASE)/'results'/'grid_perk'; RESg.mkdir(parents=True, exist_ok=True)
K.to_csv(RESg/'grid_perk.csv', index=False)
(RESg/'summary.json').write_text(json.dumps(dict(
    test='per-k slope of ln S in ln T against alpha_k/k (Theorem 1)',
    n_pairs=int(len(K)), slope=float(sl), slope_ci95=[float(lo[0]), float(hi[0])],
    intercept=float(ic), intercept_ci95=[float(lo[1]), float(hi[1])], r2=float(r2),
    ci_method='bootstrap over cells, 2000 resamples',
    per_k_mean_excess={int(k_): float((K[K.k==k_].coef-K[K.k==k_].pred_rec).mean())
                       for k_ in (1,2,3)},
    note='measured slope sits just above the lower bound at every k, as a bound tight in rate should'),
    indent=1))
print('grid per-k saved')

# 2. same test on the chain family
def wide_chain(H, W, r, p_adv):
    nS = H + W; P = np.zeros((nS, 2, nS)); lobby = list(range(W)); entry = W
    for w in lobby:
        others = [x for x in lobby if x != w] or [w]
        P[w, HOLD, others] = 1.0/len(others)
        P[w, ADVANCE, entry] += p_adv
        P[w, ADVANCE, others] += (1-p_adv)/len(others)
    for j in range(H-1):
        i = W + j; prev = (i-1) if j > 0 else lobby[0]
        P[i, HOLD, i] = 1-r; P[i, HOLD, prev] += r
        P[i, ADVANCE, i+1] = p_adv; P[i, ADVANCE, i] = max(0, 1-p_adv-r)
        P[i, ADVANCE, prev] += r; P[i, ADVANCE] /= P[i, ADVANCE].sum()
    P[nS-1, :, :] = 0.0
    return P, {nS-1}, np.tile(np.array([0.5, 0.5]), (nS, 1))

def perk_core(P, U, pi, k, S=50.0, rho=0.5):
    nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    Hd = int(E.distances(P, U, nS, 2)[0])
    Tw = [T for T in T_CAND if T >= 4*(Hd-k)/rho and 0.01 < vprob(P,U,pi,T,k,1.0,mu) < 0.995]
    if len(Tw) < 3: return dict(usable=False, why=f'window {len(Tw)}')
    pts = []
    for T in Tw:
        e0 = vprob(P, U, pi, T, k, 1.0, mu)
        for eta in (e0/30, e0/300):
            Sr = req_S(P, U, pi, T, k, eta, mu)
            if np.isfinite(Sr) and Sr > 1.001: pts.append((T, eta, float(np.log(Sr))))
    if len(pts) < 6: return dict(usable=False, why=f'{len(pts)} points')
    d_ = pd.DataFrame(pts, columns=['T','eta','lnS'])
    y = d_['lnS'].values - np.log(1/d_['eta'])/k
    c = np.polyfit(np.log(d_['T']), y, 1)
    m0 = [m_fast(P, U, pi, k, T) for T in Tw]
    mk = [m_pol(P, U, policy_fast(P, U, pi, T, k, S), k, T) for T in Tw]
    if min(m0) < 1e-9 or min(mk) < 1e-9: return dict(usable=False, why='m=0')
    a0 = float(np.polyfit(np.log(Tw), np.log(m0), 1)[0])
    ak = float(np.polyfit(np.log(Tw), np.log(mk), 1)[0])
    return dict(usable=True, coef=float(c[0]), a0=a0, ak=ak, npts=len(d_), nTw=len(Tw))

chain_cells = [v['cfg'] for v in Runner('e1_alpha').done().values()
               if v.get('status') == 'ok' and (v['result'] or {}).get('usable')]
cfgs = [dict(H=int(c['H']), W=int(c['W']), r=float(c['r']), p=float(c['p']), k=k, v=2)
        for c in chain_cells for k in (1, 2, 3)]
print(len(cfgs), 'chain (cell, k) configs')
rc = Runner('e1_chain_perk')
for cfg in cfgs:
    with rc.job(cfg) as job:
        if job.skipped: continue
        P, U, pi = wide_chain(cfg['H'], cfg['W'], cfg['r'], cfg['p'])
        job.result = perk_core(P, U, pi, cfg['k'])

Kc = rc.frame(); Kc = Kc[Kc.usable == True].copy()
Kc['pred_rec'] = Kc.ak / Kc.k
Kc['irrev'] = Kc.a0 < 0.05
print(f"\n{len(Kc)} usable chain pairs  (irreversible-like: {int(Kc.irrev.sum())})")
print(f"{'k':>3}{'group':>8}{'n':>5}{'mean coef':>11}{'mean ak/k':>11}{'prediction':>12}")
for k_ in (1, 2, 3):
    for g, s in [('irrev', Kc[(Kc.k==k_) & Kc.irrev]), ('recov', Kc[(Kc.k==k_) & ~Kc.irrev])]:
        if len(s) == 0: continue
        pred = '1 (Thm 3)' if g == 'irrev' else 'ak/k (Thm 1)'
        print(f"{k_:>3}{g:>8}{len(s):>5}{s.coef.mean():>11.3f}{s.pred_rec.mean():>11.3f}{pred:>12}")
