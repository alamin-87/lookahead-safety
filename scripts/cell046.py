# notebook cell 46
d = run.frame(); ok = d[d.usable == True]
z = ok[ok.r == 0.0]
print(f"{len(z)} irreversible cells measured\n")
print(f"{'H':>4}{'p':>7}{'m(200)':>9}{'m(700)':>9}{'m(1500)':>10}{'coef':>9}{'n':>5}{'kept':>7}")
kept=[]
for _, row in z.sort_values(['H','p']).iterrows():
    P,U,pi = wide_chain(int(row.H),4,0.0,row.p); nS=P.shape[0]
    ms=[m_of(P,U,pi,nS,2,T) for T in [200,700,1500]]
    k_ = ms[2] >= 0.999
    if k_: kept.append(dict(H=row.H,p=row.p,a0=0.0,coef=row.coef,n=row.n))
    print(f"{row.H:>4.0f}{row.p:>7.2f}{ms[0]:>9.3f}{ms[1]:>9.3f}{ms[2]:>10.3f}"
          f"{row.coef:>9.3f}{row.n:>5.0f}{str(k_):>7}")

# rebuild with the longer-horizon criterion for the irreversible endpoint
R4 = pd.concat([R3[R3.a0>0][['H','p','a0','coef','n']], pd.DataFrame(kept)],
               ignore_index=True)
A,C = R4.a0.values, R4.coef.values
sl3,ic3 = np.polyfit(A,C,1); pr=sl3*A+ic3
n=len(A); se3=np.sqrt(((C-pr)**2).sum()/(n-2)/((A-A.mean())**2).sum())
print(f"\ncells {len(R4)}  (irreversible {int((R4.a0==0).sum())})")
print(f"coef = {sl3:.3f}(±{1.96*se3:.3f})*alpha0 + {ic3:.3f}"
      f"   R2={1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.4f}")
print(f"irreversible mean {R4[R4.a0==0].coef.mean():.3f} "
      f"(sd {R4[R4.a0==0].coef.std():.3f})")
