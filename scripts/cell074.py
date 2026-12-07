# notebook cell 74
from scipy.stats import ttest_ind

def wmean(sub):
    w = 1/sub.se.values**2
    return float(np.sum(w*sub.coef.values)/w.sum()), float(1.96*np.sqrt(1/w.sum()))

Gok = G[G.usable == True].copy()
lo = Gok[Gok.alpha0 <= 0.05]; hi = Gok[Gok.alpha0 >= 0.90]
hi_clean = hi[hi.alpha0 <= 1.10]               # drop likely transients (alpha0 > 1)

print(f"{'group':<30}{'n':>4}{'weighted (95%)':>20}{'unweighted':>14}{'theory':>8}")
for name, sub, th in [('alpha0 <= 0.05', lo, 1.0),
                      ('alpha0 >= 0.90', hi, 0.0),
                      ('0.90 <= alpha0 <= 1.10', hi_clean, 0.0)]:
    if len(sub) == 0: print(f'{name:<30}   0'); continue
    m, ci = wmean(sub)
    inside = 'yes' if abs(m-th) <= ci else 'NO'
    print(f"{name:<30}{len(sub):>4}{m:>+11.3f} ± {ci:.3f}{sub.coef.mean():>+11.3f}"
          f"{th:>8.1f}   inside CI: {inside}")

if len(lo) >= 2 and len(hi) >= 2:
    t, pv = ttest_ind(lo.coef, hi.coef, equal_var=False)
    print(f"\nseparation {wmean(lo)[0]-wmean(hi)[0]:+.3f}   Welch t={t:.2f}  p={pv:.2e}")

print("\n--- chain family, for comparison ---")
print("alpha0 <= 0.05   +0.958 ± 0.059   (n=19)")
print("alpha0 >= 0.90   +0.090 ± 0.121   (n=16)")

print("\n--- why are r=0 cells unusable? ---")
bad0 = G[(G.r == 0.0) & (G.usable != True)]
print(bad0[['n','p','why']].to_string(index=False))
print("\nr=0 usable:", Gok[Gok.r==0.0][['n','p','alpha0','coef','se']].to_string(index=False))
