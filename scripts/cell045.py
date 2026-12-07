# notebook cell 45
# strengthen the left endpoint: more irreversible cells (r = 0, m^0 -> const)
extra = [dict(H=H, W=4, r=0.0, p=p) for H in (6,8,10) for p in
         (0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.10,0.12)]
run = Runner('e1_alpha')          # same store, so finished cells are skipped
for cfg in extra:
    with run.job(cfg) as job:
        if job.skipped: continue
        job.result = measure_cell(**cfg)

d = run.frame(); ok = d[d.usable == True]
rows=[]
for _, row in ok.iterrows():
    P,U,pi = wide_chain(int(row.H), 4, row.r, row.p); nS=P.shape[0]
    ms=np.array([m_of(P,U,pi,nS,2,T) for T in [200,320,480,700]])
    if ms[-1] < 1.0: continue
    plateaued = ms[-1] > 0.95 and ms[-1]/ms[-2] < 1.02
    a0 = 0.0 if plateaued else np.polyfit(np.log([200,320,480,700]), np.log(ms),1)[0]
    rows.append(dict(H=row.H, r=row.r, p=row.p, a0=a0, coef=row.coef, n=row.n))
R3 = pd.DataFrame(rows)

A,C = R3.a0.values, R3.coef.values
sl2,ic2 = np.polyfit(A,C,1); pr=sl2*A+ic2
n=len(A); se2=np.sqrt(((C-pr)**2).sum()/(n-2)/((A-A.mean())**2).sum())
print(f"cells: {len(R3)}  (irreversible {int((R3.a0==0).sum())})")
print(f"coef = {sl2:.3f}(±{1.96*se2:.3f})*alpha0 + {ic2:.3f}"
      f"   R2={1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.4f}")
print(f"theory: -1.000*alpha0 + 1.000")
print(f"irreversible mean {R3[R3.a0==0].coef.mean():.3f} "
      f"(sd {R3[R3.a0==0].coef.std():.3f}, n={int((R3.a0==0).sum())})")
