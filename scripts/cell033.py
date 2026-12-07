# notebook cell 33
# irreversible cells, alpha_0 = 0 by construction (m is constant)
for p in [0.03, 0.05, 0.07]:
    P,U,pi = wide_chain(6,4,0.0,p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    rows=[]
    for k in [1,2,3]:
        for T in [120,200,320,480,700]:
            if T < 4*(6-k)/0.5: continue
            e0=E.violation_prob(P,U,pi,nS,2,T,k,1.0,mu)
            if not (0.01<e0<0.995): continue
            for eta in [e0/30, e0/300]:
                S=E.required_S(P,U,pi,nS,2,T,k,eta,mu)
                if np.isfinite(S) and S>1.001: rows.append((T,k,eta,float(np.log(S))))
    if len(rows)<6: print(f"p={p}: too few points"); continue
    d=pd.DataFrame(rows,columns=['T','k','eta','lnS'])
    y=d['lnS'].values-np.log(1/d['eta'])/d['k']
    X=np.column_stack([np.log(d['T']/d['k']), np.ones(len(d))])
    c,*_=np.linalg.lstsq(X,y,rcond=None)
    A0=np.append(A0,0.0); CF=np.append(CF,c[0])
    print(f"irreversible p={p}: alpha_0 = 0,  coef = {c[0]:.3f},  n={len(d)}")

sl,ic=np.polyfit(A0,CF,1); pr=sl*A0+ic
print(f"\nALL {len(A0)} cells:  coef = {sl:.3f}*alpha_0 + {ic:.3f}"
      f"   R2 = {1-((CF-pr)**2).sum()/((CF-CF.mean())**2).sum():.4f}")
print(f"theory:                 -1.000*alpha_0 + 1.000")
