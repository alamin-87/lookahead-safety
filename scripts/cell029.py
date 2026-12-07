# notebook cell 29
res2 = [x for x in res if x[1] > 0.0]          # recoverable only
A=np.array([x[0] for x in res2]); C=np.array([x[3] for x in res2])
sl,ic=np.polyfit(A,C,1); pr=sl*A+ic
r2=1-((C-pr)**2).sum()/((C-C.mean())**2).sum()
print(f"recoverable cells only (n={len(A)}):")
print(f"  coef = {sl:.3f}*alpha + {ic:.3f}   R2 = {r2:.4f}")
print(f"  at alpha=0 -> {ic:.3f}    at alpha=1 -> {sl+ic:.3f}")

print("\nirreversible cells, treated separately (m is constant, alpha undefined):")
for p in [0.03, 0.05, 0.07]:
    P,U,pi = wide_chain(6,4,0.0,p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    Ts=[200,320,480,700]
    print(f"  p={p}:  m = {[round(m_of(P,U,pi,nS,2,T),3) for T in Ts]}")
