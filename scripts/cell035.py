# notebook cell 35
d = run.frame()
ok = d[d.usable == True].copy()

rows=[]
for _, row in ok.iterrows():
    P,U,pi = wide_chain(int(row.H), int(row.W), row.r, row.p); nS=P.shape[0]
    Ts=[200,320,480,700]
    ms=np.array([m_of(P,U,pi,nS,2,T) for T in Ts])
    plateaued = ms[-1] > 0.95 and (ms[-1]/ms[-2]) < 1.02      # saturated at ~1
    growing   = ms[-1]/ms[1] > 1.15                            # still climbing
    a0 = 0.0 if plateaued else np.polyfit(np.log(Ts), np.log(ms), 1)[0]
    rows.append(dict(H=row.H, r=row.r, p=row.p, coef=row.coef, n=row.n,
                     m1=ms[1], mlast=ms[-1], a0=a0,
                     kind='irrev' if plateaued else ('recov' if growing else 'transient')))
R=pd.DataFrame(rows)
print(R.groupby('kind').size().to_dict())
print(R.sort_values('a0')[['kind','H','r','p','m1','mlast','a0','coef','n']]
      .to_string(index=False, float_format=lambda x: f'{x:.3f}'))

good = R[R.kind != 'transient']
A,C = good.a0.values, good.coef.values
sl,ic = np.polyfit(A,C,1); pr=sl*A+ic
print(f"\nexcluding transients (n={len(A)}):  coef = {sl:.3f}*alpha0 + {ic:.3f}"
      f"   R2={1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.4f}")
print("theory: -1.000*alpha0 + 1.000")
