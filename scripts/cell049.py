# notebook cell 49
d = run.frame(); ok = d[d.usable == True]
rows=[]
for _, row in ok.iterrows():
    P,U,pi = wide_chain(int(row.H), 4, row.r, row.p); nS=P.shape[0]
    ms=np.array([m_of(P,U,pi,nS,2,T) for T in [200,320,480,700]])
    m1500 = m_of(P,U,pi,nS,2,1500)
    if m1500 < 0.999: continue
    plateaued = ms[-1] > 0.95 and ms[-1]/ms[-2] < 1.02
    a0 = 0.0 if plateaued else np.polyfit(np.log([200,320,480,700]), np.log(ms),1)[0]
    rows.append(dict(H=row.H, r=row.r, p=row.p, a0=a0, coef=row.coef, n=row.n))
R5 = pd.DataFrame(rows)

print(f"{'min points':>12}{'cells':>7}{'irrev':>7}{'slope':>9}{'ci95':>8}"
      f"{'intercept':>11}{'R2':>8}{'irrev mean':>12}")
for nmin in [12, 18, 24, 30]:
    g = R5[R5.n >= nmin]
    if len(g) < 8: continue
    A,C = g.a0.values, g.coef.values
    s_,i_ = np.polyfit(A,C,1); pr=s_*A+i_
    se_=np.sqrt(((C-pr)**2).sum()/(len(A)-2)/((A-A.mean())**2).sum())
    r2_=1-((C-pr)**2).sum()/((C-C.mean())**2).sum()
    im = g[g.a0==0].coef
    print(f"{nmin:>12}{len(g):>7}{len(im):>7}{s_:>9.3f}{1.96*se_:>8.3f}"
          f"{i_:>11.3f}{r2_:>8.4f}{im.mean():>12.3f}")

print(f"\ncorr(coef, n) overall: {pearsonr(R5.n, R5.coef)[0]:+.3f}")
for nmin in [18, 24]:
    g = R5[R5.n >= nmin]
    print(f"  after n>={nmin}: {pearsonr(g.n, g.coef)[0]:+.3f}  (n={len(g)})")
