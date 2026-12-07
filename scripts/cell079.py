# notebook cell 79
K = rk.frame(); K = K[K.usable == True].copy()
K['pred_rec'] = K.ak / K.k            # Theorem 1: slope alpha_k / k
K['plateau']  = K.a0 < 0.05           # irreversible by excursion structure

print("per k -- instance-level means (no per-cell se, no weights):")
print(f"{'k':>3}{'n':>5}{'mean coef':>11}{'mean ak/k':>11}{'mean coef-ak/k':>16}"
      f"{'sd':>7}{'corr':>7}")
for k in (1, 2, 3):
    s = K[K.k == k]
    d = s.coef - s.pred_rec
    cr = np.corrcoef(s.coef, s.pred_rec)[0,1] if s.pred_rec.std() > 0 else np.nan
    print(f"{k:>3}{len(s):>5}{s.coef.mean():>11.3f}{s.pred_rec.mean():>11.3f}"
          f"{d.mean():>+16.3f}{d.std():>7.3f}{cr:>7.2f}")

# across all (cell,k): does coef track alpha_k/k with slope 1, intercept 0?
sl, ic = np.polyfit(K.pred_rec, K.coef, 1)
pr = sl*K.pred_rec + ic
r2 = 1 - ((K.coef-pr)**2).sum()/((K.coef-K.coef.mean())**2).sum()
rng = np.random.default_rng(0); cells_ = K[['grid','r','p']].drop_duplicates().values
bs = []
for _ in range(2000):
    pick = cells_[rng.integers(0, len(cells_), len(cells_))]
    B = pd.concat([K[(K.grid==g)&(K.r==r_)&(K.p==p_)] for g,r_,p_ in pick])
    bs.append(np.polyfit(B.pred_rec, B.coef, 1))
bs = np.array(bs)
lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
print(f"\ncoef vs alpha_k/k, all (cell,k), n={len(K)}:")
print(f"   slope {sl:.3f}  [{lo[0]:.3f}, {hi[0]:.3f}]   "
      f"intercept {ic:+.3f}  [{lo[1]:+.3f}, {hi[1]:+.3f}]   R2 {r2:.3f}")
print("   Theorem 1 predicts slope 1, intercept 0   (95% CIs: cell bootstrap)")

print(f"\nplateau (irreversible-like) pairs: {int(K.plateau.sum())}, "
      f"mean coef {K[K.plateau].coef.mean() if K.plateau.any() else float('nan'):.3f}"
      f"   (Theorem 3 predicts 1 for every k)")
