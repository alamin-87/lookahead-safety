# notebook cell 14
# absolute target, chosen per-r to sit well below eta_0 at the SMALLEST T
rows=[]
for r in [0.0, 0.05, 0.15, 0.3, 0.5, 0.8]:
    P,U,pi = E.build_chain(12, r); mu=np.zeros(13); mu[0]=1.0
    e_small = E.violation_prob(P,U,pi,13,2,20,k=2,S=1.0,mu=mu)   # eta0 at T=20
    if e_small < 1e-6: print(f"r={r}: base too safe even at T=20, skip"); continue
    etas = [e_small/30, e_small/300]
    for k in [1,2,3]:
        for T in [20,30,45,60,80,110]:
            for eta in etas:
                S = E.required_S(P,U,pi,13,2,T,k,eta,mu)
                if np.isfinite(S) and S>1.001:
                    rows.append(dict(r=r,k=k,T=T,eta=eta,lnS=float(np.log(S))))
D=pd.DataFrame(rows); print(len(D),'points')

print(f"\n{'r':>5}  {'model':<13}{'coef':>9}{'R2':>9}{'n':>4}")
for r in sorted(D.r.unique()):
    d=D[D.r==r]
    if len(d)<6: continue
    for nm,term in [('irreversible', np.log(d['T']/d['k'])),
                    ('recoverable ', np.log(d['T'])/d['k'])]:
        X=np.column_stack([term, np.log(1/d['eta'])/d['k'], np.ones(len(d))])
        c,*_=np.linalg.lstsq(X,d['lnS'].values,rcond=None)
        res=d['lnS'].values-X@c
        r2=1-(res**2).sum()/((d['lnS']-d['lnS'].mean())**2).sum()
        print(f"{r:>5}  {nm:<13}{c[0]:>9.3f}{r2:>9.4f}{len(d):>4}")
    print()
