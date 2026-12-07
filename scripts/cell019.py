# notebook cell 19
H, T_ref = 6, 120
cal6 = {}
for r in [0.0, 0.15, 0.3, 0.45, 0.6]:
    p = calibrate(H, r, 2, T_ref)
    if p is not None: cal6[r] = p
print('calibrated:', {k2: round(v,4) for k2,v in cal6.items()})

rows=[]
for r, p in cal6.items():
    P,U,pi = E.build_chain(H, r, p_adv=p); mu=np.zeros(H+1); mu[0]=1.0
    for k in [1,2,3]:
        Tmin = 4*(H-k)/0.5
        for T in [40,60,80,120,160,220,320]:
            if T < Tmin: continue
            e0 = E.violation_prob(P,U,pi,H+1,2,T,k,1.0,mu)
            if not (0.02 < e0 < 0.995): continue
            for eta in [e0/30, e0/300]:
                S = E.required_S(P,U,pi,H+1,2,T,k,eta,mu)
                if np.isfinite(S) and S>1.001:
                    rows.append(dict(r=r,k=k,T=T,eta=eta,lnS=float(np.log(S))))
D=pd.DataFrame(rows); print(len(D),'points |', D.groupby('r').size().to_dict())

print(f"\n{'r':>5}{'irrev coef':>12}{'irrev R2':>10}{'recov coef':>12}{'recov R2':>10}{'n':>5}")
for r in sorted(D.r.unique()):
    d=D[D.r==r]
    if len(d)<6: continue
    out=[]
    for term in [np.log(d['T']/d['k']), np.log(d['T'])/d['k']]:
        X=np.column_stack([term, np.log(1/d['eta'])/d['k'], np.ones(len(d))])
        c,*_=np.linalg.lstsq(X,d['lnS'].values,rcond=None)
        res=d['lnS'].values-X@c
        out += [c[0], 1-(res**2).sum()/((d['lnS']-d['lnS'].mean())**2).sum()]
    print(f"{r:>5}{out[0]:>12.3f}{out[1]:>10.4f}{out[2]:>12.3f}{out[3]:>10.4f}{len(d):>5}")
