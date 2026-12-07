# notebook cell 113
# is the imbalance really made worse by sharpening?
print(f"{'gate':>5}{'beta':>10}{'product':>11}{'S':>11}{'imbalance':>11}")
P,U,pi = grid_r(7,0.25,0.30); k = 3
for gate in ('pls','exp'):
    for beta in (5.0, 20.0, 100.0, 1000.0):
        L, gated = logits_for(P,U,pi,k,gate,beta)
        d = E.distances(P,U,P.shape[0],2)
        rho = {}
        for lev in range(1,k+1):
            m = gated & (d==lev)
            if m.any():
                z = L[m]; rho[lev] = float(np.median(np.exp(z.max(1)-z.min(1))))
        prod = np.prod(list(rho.values())); S = max(rho.values())
        print(f"{gate:>5}{beta:>10.0f}{prod:>11.2e}{S:>11.2e}{S/prod**(1/k):>11.1f}")
print("\nif the imbalance rises with beta, the sentence is measured; if it is")
print("flat, the sentence must be cut.")
