# notebook cell 28
cells = usable[['r','p','alpha']].values.tolist()
# add irreversible anchors at small p, where eta0 is still usable
for p in [0.03, 0.05, 0.07]:
    P,U,pi = wide_chain(6,4,0.0,p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    Ts=[200,320,480,700]; ms=[m_of(P,U,pi,nS,2,T) for T in Ts]
    a=np.polyfit(np.log(Ts),np.log(np.maximum(ms,1e-12)),1)[0]
    e0=[E.violation_prob(P,U,pi,nS,2,T,2,1.0,mu) for T in [200,700]]
    print(f"anchor r=0 p={p}: alpha={a:.3f}  eta0 {e0[0]:.4f} -> {e0[1]:.4f}")
    if e0[0]>0.02 and e0[1]<0.995: cells.append([0.0,p,a])

print(f"\n{len(cells)} cells;  alpha from {min(c[2] for c in cells):.3f}"
      f" to {max(c[2] for c in cells):.3f}\n")

res=[]
for r,p,a in cells:
    P,U,pi = wide_chain(6,4,r,p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    rows=[]
    for k in [1,2,3]:
        for T in [120,200,320,480,700]:
            if T < 4*(6-k)/0.5: continue
            e0=E.violation_prob(P,U,pi,nS,2,T,k,1.0,mu)
            if not (0.01<e0<0.995): continue
            for eta in [e0/30, e0/300]:
                S=E.required_S(P,U,pi,nS,2,T,k,eta,mu)
                if np.isfinite(S) and S>1.001:
                    rows.append((T,k,eta,float(np.log(S))))
    if len(rows)<8: continue
    d=pd.DataFrame(rows, columns=['T','k','eta','lnS'])
    o=[]
    for term in [np.log(d['T']/d['k']), np.log(d['T'])/d['k']]:
        X=np.column_stack([term, np.log(1/d['eta'])/d['k'], np.ones(len(d))])
        c,*_=np.linalg.lstsq(X,d['lnS'].values,rcond=None)
        rr=d['lnS'].values-X@c
        o += [c[0], 1-(rr**2).sum()/((d['lnS']-d['lnS'].mean())**2).sum()]
    res.append((a,r,p,o[0],o[1],o[2],o[3],len(d)))

res.sort()
print(f"{'alpha':>7}{'r':>6}{'p':>6}{'irrev':>9}{'R2':>8}{'recov':>9}{'R2':>8}{'n':>5}")
for a,r,p,ci,ri,cr,rr2,n in res:
    print(f"{a:>7.3f}{r:>6.2f}{p:>6.2f}{ci:>9.3f}{ri:>8.4f}{cr:>9.3f}{rr2:>8.4f}{n:>5}")

A=np.array([x[0] for x in res]); C=np.array([x[3] for x in res])
if len(A)>3:
    sl,ic=np.polyfit(A,C,1); pr=sl*A+ic
    print(f"\nirrev coef = {sl:.3f}*alpha + {ic:.3f}   "
          f"R2={1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.4f}")
    print(f"theory: coef ~ 1 at alpha=0, falling toward 0 as alpha -> 1")
    print(f"        predicted at alpha=0: {ic:.3f}   at alpha=1: {sl+ic:.3f}")
