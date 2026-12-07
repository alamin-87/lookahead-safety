# notebook cell 87
# is the drift an arrival-transient artefact?
def arrival_time(P, U, pi, k):
    """expected first entry into the gated region under the base policy"""
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P, U, nS, 2); g = (d <= k); g[Ul] = False
    Tm = np.einsum('sa,sat->st', pi, P)
    v = np.zeros(nS); v[0] = 1.0; ex = 0.0; mass = 0.0
    for t in range(1, 4001):
        nxt = v @ Tm
        arr = float(nxt[g].sum())
        ex += t*arr; mass += arr
        v = nxt.copy(); v[g] = 0.0; v[Ul] = 0.0
        if mass > 0.999: break
    return ex/max(mass, 1e-12)

def slope_gate_window(P, U, pi, k, Ts):
    nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    ys = []
    for T in Ts:
        S = reqS_gate(P, U, pi, k, int(T), 1e-3, mu)
        ys.append(np.log(S) if np.isfinite(S) and S > 1.001 else None)
    ok = [(T, y) for T, y in zip(Ts, ys) if y is not None]
    if len(ok) < 2: return None
    Tv, yv = map(np.array, zip(*ok))
    return float((yv[-1]-yv[-2])/np.log(Tv[-1]/Tv[-2]))

print(f"{'n':>4}{'states':>7}{'arrival':>9}{'k':>3}"
      f"{'fixed T':>10}{'scaled T':>10}{'theory':>8}   window")
rows = []
for n in (7, 9, 15, 21):
    for r, p, reg in ((0.0, 0.18, 'irrev'), (0.25, 0.3, 'recov')):
        P, U, pi = grid_r(n, r, p); nS = P.shape[0]
        for k in (1, 3):
            tau = arrival_time(P, U, pi, k)
            fixed  = (500, 1000, 2000, 4000)
            scaled = tuple(int(round(tau*c)) for c in (20, 40, 80, 160))
            a = slope_gate_window(P, U, pi, k, fixed)
            b = slope_gate_window(P, U, pi, k, scaled)
            th = 1.0 if reg == 'irrev' else 1.0/k
            rows.append(dict(n=n, states=nS, regime=reg, k=k, tau=tau,
                             fixed=a, scaled=b, theory=th))
            f = f'{a:.3f}' if a else '--'; g_ = f'{b:.3f}' if b else '--'
            print(f"{n:>4}{nS:>7}{tau:>9.1f}{k:>3}{f:>10}{g_:>10}{th:>8.3f}   {scaled}")

W = pd.DataFrame(rows)
print("\ndrift across sizes (smallest -> largest), per regime and k:")
for reg in ('irrev', 'recov'):
    for k in (1, 3):
        s = W[(W.regime == reg) & (W.k == k)].sort_values('states').dropna(subset=['fixed'])
        if len(s) >= 3:
            df_ = s.fixed.iloc[-1]-s.fixed.iloc[0]
            ds_ = (s.scaled.iloc[-1]-s.scaled.iloc[0]) if s.scaled.notna().all() else float('nan')
            print(f"  {reg} k={k}:  fixed window {df_:+.3f}   scaled window {ds_:+.3f}")
W.to_csv(f'{BASE}/results/deployed_gate/window_check.csv', index=False)
