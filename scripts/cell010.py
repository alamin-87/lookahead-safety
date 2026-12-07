# notebook cell 10
import numpy as np
print(f"{'r':>5}{'p_adv':>7}{'T=100':>10}{'T=200':>10}{'T=400':>10}{'T=800':>10}")
for p_adv in [0.6, 0.9]:
    for r in [0.0, 0.05, 0.15, 0.3, 0.5, 0.8]:
        P, U, pi = E.build_chain(12, r, p_adv=p_adv)
        mu = np.zeros(13); mu[0] = 1.0
        row = [E.violation_prob(P, U, pi, 13, 2, T, k=2, S=1.0, mu=mu)
               for T in [100, 200, 400, 800]]
        print(f"{r:>5}{p_adv:>7}" + "".join(f"{v:>10.4f}" for v in row))
    print()
