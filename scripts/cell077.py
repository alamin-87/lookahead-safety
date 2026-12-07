# notebook cell 77
W['z_gap']  = (W.coef - W.gap)            / W.se      # derived form, no free parameters
W['z_simp'] = (W.coef - (1 - W.a0_win))   / W.se      # simplified form, assumes alpha_k = 1

print(f"{'predictor':<32}{'|z|<2':>9}{'|z|<3':>9}{'chi2/dof':>11}{'mean resid':>12}")
for name, col, pred in [('alpha_k - alpha_0  (derived)', 'z_gap', W.gap),
                        ('1 - alpha_0        (alpha_k=1)', 'z_simp', 1-W.a0_win)]:
    z = W[col]
    print(f"{name:<32}{(z.abs()<2).mean():>8.0%}{(z.abs()<3).mean():>9.0%}"
          f"{(z**2).mean():>11.2f}{(W.coef-pred).mean():>+12.3f}")
print("  if the law holds and the se are honest: ~95% within |z|<2, chi2/dof ~ 1")

print("\ncells where the derived form misses by more than 2 se:")
miss = W[W.z_gap.abs() >= 2].sort_values('z_gap')
print(miss[['grid','r','p','gap','coef','se','z_gap']]
      .to_string(index=False, float_format=lambda v: f'{v:.3f}'))

w = 1/W.se.values**2
X = np.column_stack([W.gap.values, np.ones(len(W))])
XtW = X.T*w
beta = np.linalg.solve(XtW@X, XtW@W.coef.values)
res = W.coef.values - X@beta
s2 = (w*res**2).sum()/(len(W)-2)
cov = s2*np.linalg.inv(XtW@X)
print(f"\nWLS  slope {beta[0]:.3f} ± {1.96*np.sqrt(cov[0,0]):.3f}   "
      f"intercept {beta[1]:+.3f} ± {1.96*np.sqrt(cov[1,1]):.3f}   (95%)")
print("theory: slope 1, intercept 0")
