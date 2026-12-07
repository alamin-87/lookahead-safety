# notebook cell 50
# pre-register the filter, then report both endpoints only
g = R5[R5.n >= 18]
lo = g[g.a0 <= 0.05].coef; hi = g[g.a0 >= 0.90].coef
print(f"filter: n >= 18 points per cell   ({len(g)} cells)\n")
print(f"  alpha_0 <= 0.05 :  mean {lo.mean():+.3f}  sd {lo.std():.3f}  n={len(lo)}")
print(f"  alpha_0 >= 0.90 :  mean {hi.mean():+.3f}  sd {hi.std():.3f}  n={len(hi)}")
from scipy.stats import ttest_ind
t,pv = ttest_ind(lo, hi, equal_var=False)
print(f"\n  separation: {lo.mean()-hi.mean():+.3f}   Welch t={t:.2f}  p={pv:.2e}")
print(f"  theory predicts 1.000 and 0.000, separation 1.000")
