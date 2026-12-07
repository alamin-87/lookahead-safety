# notebook cell 18
for H in [8, 6]:
    print(f"--- H = {H}, T_ref = 120, k = 2  (Thm 3 needs T >= {4*(H-2)/0.5:.0f}) ---")
    for r in [0.0, 0.2, 0.4, 0.6, 0.75, 0.85]:
        p = calibrate(H, r, 2, 120)
        if p is None:
            print(f"  r={r:<5} uncalibratable"); continue
        P,U,pi = E.build_chain(H, r, p_adv=p); mu=np.zeros(H+1); mu[0]=1.0
        row=[E.violation_prob(P,U,pi,H+1,2,T,2,1.0,mu) for T in [40,80,120,200,320]]
        print(f"  r={r:<5} p*={p:.4f}   eta0:" + "".join(f"{v:>9.4f}" for v in row))
    print()
