# notebook cell 112
# confirm the AM-GM reading: S = (product)^(1/k) iff the ratios are equal
import numpy as np
print(f"{'k':>3}{'gate':>6}{'product':>12}{'S':>11}{'prod^(1/k)':>12}{'S/prod^(1/k)':>14}")
for k, rows in [(2, {'pls':[1.22e4,3.59], 'exp':[9.30e3,5.02], 'bb':[2.35e2,2.35e2]}),
                (3, {'pls':[6.95e3,6.36,1.20], 'exp':[4.17e3,1.09e1,1.28],
                     'bb':[4.69e1,4.69e1,4.69e1]})]:
    for g, rho in rows.items():
        prod = np.prod(rho); S = max(rho)
        print(f"{k:>3}{g:>6}{prod:>12.2e}{S:>11.2e}{prod**(1/k):>12.2e}"
              f"{S/prod**(1/k):>14.1f}")
print("\nbang-bang should read 1.0; the smooth gates' excess is exactly the")
print("imbalance, and ln of that excess is the slope difference.")
