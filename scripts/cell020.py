# notebook cell 20
def excursions(H, r, p_adv, k, T):
    """expected number of entries into the gated region within T steps"""
    P,U,pi = E.build_chain(H, r, p_adv=p_adv); nS=H+1
    d = E.distances(P,U,nS,2); gated={s for s in range(nS) if s not in U and d[s]<=k}
    Tm = np.einsum('sa,sat->st', pi, P)
    v = np.zeros(nS); v[0]=1.0; m=0.0
    for _ in range(T):
        m += sum(v[s]*Tm[s,t] for s in range(nS) if s not in gated for t in gated)
        v = v @ Tm
        for u in U: v[u]=0.0
    return m

print(f"{'r':>6}{'p*':>9}{'m (T=120)':>12}{'m (T=320)':>12}{'irrev coef':>12}")
coefs={0.0:1.387, 0.15:0.820, 0.3:0.691, 0.45:0.643, 0.6:0.616}
for r,p in cal6.items():
    m1=excursions(6,r,p,2,120); m2=excursions(6,r,p,2,320)
    print(f"{r:>6}{p:>9.4f}{m1:>12.3f}{m2:>12.3f}{coefs[r]:>12.3f}")
