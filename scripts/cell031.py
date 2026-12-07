# notebook cell 31
print(f"{'r':>6}{'p':>6}{'alpha_0':>10}{'1-alpha_0':>11}{'coef':>9}{'diff':>9}")
A0=[];C=[]
for (a,r,p,ci,_,_,_,_) in res2:
    Ts=[200,320,480]
    W=wide_chain(6,4,r,p); nS=W[0].shape[0]
    m0=[m_of(*W[:3],nS,2,T) for T in Ts]
    a0=np.polyfit(np.log(Ts),np.log(m0),1)[0]
    A0.append(a0); C.append(ci)
    print(f"{r:>6.2f}{p:>6.2f}{a0:>10.3f}{1-a0:>11.3f}{ci:>9.3f}{ci-(1-a0):>9.3f}")

A0=np.array(A0); C=np.array(C)
sl,ic=np.polyfit(A0,C,1); pr=sl*A0+ic
print(f"\n  coef = {sl:.3f}*alpha_0 + {ic:.3f}   R2 = "
      f"{1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.4f}")
print(f"  theory  coef = -1.000*alpha_0 + 1.000")
print(f"  residual against 1-alpha_0:  mean {np.mean(C-(1-A0)):+.3f}  "
      f"max|.| {np.max(np.abs(C-(1-A0))):.3f}")
