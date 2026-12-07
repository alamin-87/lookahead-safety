# notebook cell 32
print(f"{'r':>6}{'p':>6}{'a0':>8}{'1-a0':>8}{'coef(free)':>12}{'coef(fixed)':>13}{'R2':>8}")
A0=[];CF=[]
for (a,r,p,ci,_,_,_,_) in res2:
    W=wide_chain(6,4,r,p); P,U,pi=W; nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    Ts=[200,320,480]
    a0=np.polyfit(np.log(Ts),np.log([m_of(P,U,pi,nS,2,T) for T in Ts]),1)[0]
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
    d=pd.DataFrame(rows,columns=['T','k','eta','lnS'])
    # theory fixes the eta coefficient at exactly 1/k: subtract it first
    y = d['lnS'].values - np.log(1/d['eta'])/d['k']
    X = np.column_stack([np.log(d['T']/d['k']), np.ones(len(d))])
    c,*_ = np.linalg.lstsq(X, y, rcond=None)
    res_= y - X@c
    r2 = 1-(res_**2).sum()/((y-y.mean())**2).sum()
    A0.append(a0); CF.append(c[0])
    print(f"{r:>6.2f}{p:>6.2f}{a0:>8.3f}{1-a0:>8.3f}{ci:>12.3f}{c[0]:>13.3f}{r2:>8.4f}")

A0=np.array(A0); CF=np.array(CF)
sl,ic=np.polyfit(A0,CF,1); pr=sl*A0+ic
print(f"\n  coef = {sl:.3f}*alpha_0 + {ic:.3f}   R2 = "
      f"{1-((CF-pr)**2).sum()/((CF-CF.mean())**2).sum():.4f}")
print(f"  theory:  -1.000*alpha_0 + 1.000")
print(f"  residual vs 1-alpha_0:  mean {np.mean(CF-(1-A0)):+.3f}  "
      f"max|.| {np.max(np.abs(CF-(1-A0))):.3f}")
