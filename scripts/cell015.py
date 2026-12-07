# notebook cell 15
print("minimum-T required by Thm 3 (H=12, rho=0.5, k=2):", 4*(12-2)/0.5)
print()
print(f"{'p_adv':>7}{'r':>6}" + "".join(f"{f'T={T}':>10}" for T in [80,120,200,320,500]))
for p_adv in [0.30, 0.15, 0.08]:
    for r in [0.0, 0.3, 0.5]:
        P,U,pi = E.build_chain(12, r, p_adv=p_adv)
        mu=np.zeros(13); mu[0]=1.0
        row=[E.violation_prob(P,U,pi,13,2,T,k=2,S=1.0,mu=mu) for T in [80,120,200,320,500]]
        print(f"{p_adv:>7}{r:>6}" + "".join(f"{v:>10.4f}" for v in row))
    print()
