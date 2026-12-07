# notebook cell 52
d = run.frame(); ok = d[d.usable == True]
rows=[]
for _, row in ok.iterrows():
    P,U,pi = wide_chain(int(row.H), 4, row.r, row.p); nS=P.shape[0]
    ms=np.array([m_of(P,U,pi,nS,2,T) for T in [200,320,480,700]])
    if m_of(P,U,pi,nS,2,1500) < 0.999: continue
    plateaued = ms[-1] > 0.95 and ms[-1]/ms[-2] < 1.02
    a0 = 0.0 if plateaued else float(np.polyfit(np.log([200,320,480,700]), np.log(ms),1)[0])
    rows.append(dict(H=row.H, r=row.r, p=row.p, a0=a0, coef=row.coef, n=row.n))
R5 = pd.DataFrame(rows)
g = R5[R5.n >= 18]
print(f"{len(g)} cells   (alpha0<=0.05: {int((g.a0<=0.05).sum())}, "
      f"alpha0>=0.90: {int((g.a0>=0.90).sum())})")

rows=[]
for _, x in g.iterrows():
    P,U,pi = wide_chain(int(x.H),4,x.r,x.p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    pts=[]
    for k in [1,2,3]:
        for T in [120,200,320,480,700]:
            if T < 4*(x.H-k)/0.5: continue
            e0=E.violation_prob(P,U,pi,nS,2,T,k,1.0,mu)
            if not (0.01<e0<0.995): continue
            for eta in (e0/30, e0/300):
                S=E.required_S(P,U,pi,nS,2,T,k,eta,mu)
                if np.isfinite(S) and S>1.001: pts.append((T,k,eta,float(np.log(S))))
    if len(pts) < 8: continue
    d_=pd.DataFrame(pts,columns=['T','k','eta','lnS'])
    y=d_['lnS'].values-np.log(1/d_['eta'])/d_['k']
    X=np.column_stack([np.log(d_['T']/d_['k']), np.ones(len(d_))])
    c,*_=np.linalg.lstsq(X,y,rcond=None); r_=y-X@c
    se_c=float(np.sqrt((r_**2).sum()/(len(d_)-2)*np.linalg.inv(X.T@X)[0,0]))
    rows.append(dict(H=x.H,r=x.r,p=x.p,a0=x.a0,coef=float(c[0]),se=se_c,n=len(d_)))
P_=pd.DataFrame(rows)
P_.to_csv(f'{BASE}/results/horizon_law/endpoints_with_se.csv', index=False)

print(f"\n{'group':>18}{'mean':>9}{'mean se':>10}{'sd':>9}{'n':>5}")
grp = {'alpha0 <= 0.05': P_[P_.a0<=0.05], 'alpha0 >= 0.90': P_[P_.a0>=0.90]}
for nm,sub in grp.items():
    print(f"{nm:>18}{sub.coef.mean():>9.3f}{sub.se.mean():>10.3f}"
          f"{sub.coef.std():>9.3f}{len(sub):>5}")

print()
for nm,sub in grp.items():
    w=1/sub.se.values**2
    mu_=float(np.sum(w*sub.coef.values)/w.sum()); sd_=float(np.sqrt(1/w.sum()))
    print(f"{nm:>18}  weighted {mu_:+.3f} ± {1.96*sd_:.3f} (95%)")
print("\ntheory: 1.000 and 0.000")
