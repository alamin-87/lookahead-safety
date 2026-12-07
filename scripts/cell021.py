# notebook cell 21
print(f"{'r':>6}{'alpha (m ~ T^a)':>18}{'irrev coef':>12}{'1 - alpha':>11}")
rows=[]
for r,p in cal6.items():
    Ts=[80,120,160,220,320]
    ms=[excursions(6,r,p,2,T) for T in Ts]
    a=np.polyfit(np.log(Ts), np.log(ms), 1)[0]
    rows.append((r,a,coefs[r]))
    print(f"{r:>6}{a:>18.3f}{coefs[r]:>12.3f}{1-a:>11.3f}")

A=np.array([x[1] for x in rows]); C=np.array([x[2] for x in rows])
sl,ic=np.polyfit(A,C,1)
pred=sl*A+ic
r2=1-((C-pred)**2).sum()/((C-C.mean())**2).sum()
print(f"\ncoef = {sl:.3f}*alpha + {ic:.3f},  R2 = {r2:.4f}")
print("theory: coef should fall as alpha rises; alpha=0 (single excursion) -> coef 1")
