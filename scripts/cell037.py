# notebook cell 37
import numpy as np, pandas as pd

def alpha_pair(H, W, r, p, k=2, S=50.0, Ts=(200,320,480,700)):
    P,U,pi = wide_chain(H,W,r,p); nS=P.shape[0]
    m0=[m_of(P,U,pi,nS,k,T) for T in Ts]
    mk=[m_shielded(H,W,r,p,k,S,T) for T in Ts]
    f=lambda ms: np.polyfit(np.log(Ts), np.log(np.maximum(ms,1e-12)),1)[0]
    return f(m0), f(mk), m0[-1], mk[-1]

rows=[]
for _,x in R2f.iterrows():
    a0,ak,m0L,mkL = alpha_pair(int(x.H), 4, x.r, x.p)
    rows.append(dict(H=x.H,r=x.r,p=x.p,a0=a0,ak=ak,gap=ak-a0,
                     coef=x.coef,m0=m0L,mk=mkL))
Q=pd.DataFrame(rows)
print(Q[['H','r','p','a0','ak','gap','coef']]
      .sort_values('gap').to_string(index=False,float_format=lambda v:f'{v:.3f}'))

A,C = Q.gap.values, Q.coef.values
sl,ic=np.polyfit(A,C,1); pr=sl*A+ic
n=len(A); se=np.sqrt(((C-pr)**2).sum()/(n-2)/((A-A.mean())**2).sum())
print(f"\ncoef vs (alpha_k - alpha_0):  slope {sl:.3f}(±{1.96*se:.3f})"
      f"  intercept {ic:.3f}  R2 {1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.4f}")
print("derivation predicts:  slope +1.000, intercept 0.000")
print(f"\nmean |coef - gap| = {np.mean(np.abs(C-A)):.3f}   "
      f"max = {np.max(np.abs(C-A)):.3f}")
print(f"alpha_k across cells: mean {Q.ak.mean():.3f}  sd {Q.ak.std():.3f}")
