# notebook cell 17
rows=[]
for r, p in cal.items():
    P,U,pi = E.build_chain(12, r, p_adv=p); mu=np.zeros(13); mu[0]=1.0
    for k in [1,2,3]:
        Tmin = 4*(12-k)/0.5
        for T in [80,120,160,200,260,320]:
            if T < Tmin: continue
            e0 = E.violation_prob(P,U,pi,13,2,T,k,1.0,mu)
            if not (0.02 < e0 < 0.995): continue
            for eta in [e0/30, e0/300]:
                S = E.required_S(P,U,pi,13,2,T,k,eta,mu)
                if np.isfinite(S) and S>1.001:
                    rows.append(dict(r=r,k=k,T=T,eta=eta,eta0=e0,lnS=float(np.log(S))))
D=pd.DataFrame(rows); print(len(D),'points  |  per r:', D.groupby('r').size().to_dict())

print(f"\n{'r':>5}  {'model':<13}{'coef':>9}{'R2':>9}{'max|res|':>10}{'n':>4}")
for r in sorted(D.r.unique()):
    d=D[D.r==r]
    if len(d)<6: continue
    for nm,term in [('irreversible', np.log(d['T']/d['k'])),
                    ('recoverable ', np.log(d['T'])/d['k'])]:
        X=np.column_stack([term, np.log(1/d['eta'])/d['k'], np.ones(len(d))])
        c,*_=np.linalg.lstsq(X,d['lnS'].values,rcond=None)
        res=d['lnS'].values-X@c
        r2=1-(res**2).sum()/((d['lnS']-d['lnS'].mean())**2).sum()
        print(f"{r:>5}  {nm:<13}{c[0]:>9.3f}{r2:>9.4f}{np.abs(res).max():>10.3f}{len(d):>4}")
    print()
