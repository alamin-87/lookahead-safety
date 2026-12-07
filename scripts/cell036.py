# notebook cell 36
R2f = R[(R.mlast >= 1.0) & (R.kind != 'transient')].copy()
print(f"{len(R2f)} cells after requiring m_last >= 1\n")
print(R2f.sort_values('a0')[['kind','H','r','p','mlast','a0','coef','n']]
      .to_string(index=False, float_format=lambda x: f'{x:.3f}'))

A,C = R2f.a0.values, R2f.coef.values
sl,ic = np.polyfit(A,C,1); pr=sl*A+ic
n=len(A); se=np.sqrt(((C-pr)**2).sum()/(n-2)/((A-A.mean())**2).sum())
print(f"\ncoef = {sl:.3f}(±{1.96*se:.3f})*alpha0 + {ic:.3f}"
      f"   R2={1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.4f}  n={n}")
print("theory: -1.000*alpha0 + 1.000")
print(f"\nirreversible cells (alpha0=0): mean coef {R2f[R2f.a0==0].coef.mean():.3f}"
      f"  (theory 1.0)")
hi = R2f[R2f.a0>0.9]
print(f"alpha0 > 0.9 cells:            mean coef {hi.coef.mean():.3f}"
      f"  (theory ~0)   n={len(hi)}")
