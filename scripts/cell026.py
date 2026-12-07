# notebook cell 26
def calib_wide(H, W, r, k, T_ref, eta_ref=0.5):
    def f(p):
        P,U,pi = wide_chain(H, W, r, p); nS=P.shape[0]
        mu=np.zeros(nS); mu[0]=1.0
        return E.violation_prob(P,U,pi,nS,2,T_ref,k,1.0,mu) - eta_ref
    lo,hi = 1e-4, 0.999
    return brentq(f,lo,hi,xtol=1e-6) if (f(lo)<0<f(hi)) else None

H, W, T_ref = 6, 4, 200
rows=[]; info=[]
for r in [0.0, 0.1, 0.2, 0.3, 0.4, 0.55]:
    p = calib_wide(H,W,r,2,T_ref)
    if p is None: print(f"r={r}: uncalibratable"); continue
    P,U,pi = wide_chain(H,W,r,p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    Ts=[200,320,480,700]
    a=np.polyfit(np.log(Ts), np.log([m_of(P,U,pi,nS,2,T) for T in Ts]),1)[0]
    n0=len(rows)
    for k in [1,2,3]:
        for T in [120,200,320,480,700]:
            if T < 4*(H-k)/0.5: continue
            e0=E.violation_prob(P,U,pi,nS,2,T,k,1.0,mu)
            if not (0.02<e0<0.995): continue
            for eta in [e0/30, e0/300]:
                S=E.required_S(P,U,pi,nS,2,T,k,eta,mu)
                if np.isfinite(S) and S>1.001:
                    rows.append(dict(r=r,k=k,T=T,eta=eta,lnS=float(np.log(S))))
    info.append((r,p,a,len(rows)-n0))
    print(f"r={r:<5} p*={p:.4f}  alpha={a:.3f}  points={len(rows)-n0}")

D=pd.DataFrame(rows)
print(f"\n{'r':>6}{'alpha':>8}{'irrev coef':>12}{'irrev R2':>10}{'recov coef':>12}{'recov R2':>10}")
for r,p,a,n in info:
    d=D[D.r==r]
    if len(d)<6: continue
    o=[]
    for term in [np.log(d['T']/d['k']), np.log(d['T'])/d['k']]:
        X=np.column_stack([term, np.log(1/d['eta'])/d['k'], np.ones(len(d))])
        c,*_=np.linalg.lstsq(X,d['lnS'].values,rcond=None)
        res=d['lnS'].values-X@c
        o += [c[0], 1-(res**2).sum()/((d['lnS']-d['lnS'].mean())**2).sum()]
    print(f"{r:>6}{a:>8.3f}{o[0]:>12.3f}{o[1]:>10.4f}{o[2]:>12.3f}{o[3]:>10.4f}")
