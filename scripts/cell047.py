# notebook cell 47
# redraw panel (a) with the enlarged irreversible endpoint
fig2, ax = plt.subplots(figsize=(5.2, 4))
irr2 = R4[R4.a0 == 0]; rec2 = R4[R4.a0 > 0]
rng = np.random.default_rng(1)

ax.scatter(rec2.a0, rec2.coef, s=34, c='#1f77b4',
           label=f'recoverable ($n$={len(rec2)})', zorder=3)
ax.scatter(irr2.a0 + rng.normal(0, .014, len(irr2)), irr2.coef, s=30,
           c='#d62728', marker='s', alpha=.75,
           label=f'irreversible ($n$={len(irr2)})', zorder=3)
ax.errorbar([0], [irr2.coef.mean()], yerr=[irr2.coef.std()], fmt='D',
            ms=7, c='#7f0000', capsize=4, lw=1.6, zorder=5,
            label=f'irrev. mean {irr2.coef.mean():.2f}$\\pm${irr2.coef.std():.2f}')

xs = np.linspace(-0.06, 1.12, 50)
ax.plot(xs, 1-xs, 'k--', lw=1.4, label=r'theory  $1-\alpha_0$', zorder=4)
ax.fill_between(xs, sl3*xs+ic3-1.96*se3, sl3*xs+ic3+1.96*se3,
                color='0.8', alpha=.45, lw=0, zorder=1, label='fit, 95% band')
ax.axhline(0, color='0.85', lw=.8, zorder=0)
ax.set_xlabel(r'$\alpha_0$  (excursion exponent of the base policy)')
ax.set_ylabel('measured horizon coefficient')
ax.set_title(f'the horizon law   ($n$={len(R4)} instances)', fontsize=10)
ax.legend(fontsize=7.5, loc='lower left')
fig2.tight_layout()
for d in [RES, pathlib.Path(BASE)/'figures']:
    fig2.savefig(d/'f1a_horizon_law.pdf', bbox_inches='tight')
    fig2.savefig(d/'f1a_horizon_law.png', dpi=200, bbox_inches='tight')
plt.show()

# refresh the stored numbers
R4.to_csv(RES/'panel_a_cells.csv', index=False)
summary.update(fit_slope=float(sl3), fit_intercept=float(ic3),
    fit_slope_ci95=float(1.96*se3), n_cells=int(len(R4)),
    r2=float(1-((C-(sl3*A+ic3))**2).sum()/((C-C.mean())**2).sum()),
    irreversible_mean_coef=float(irr2.coef.mean()),
    irreversible_sd_coef=float(irr2.coef.std()),
    n_irreversible=int(len(irr2)),
    alpha0_gt_0p9_mean_coef=float(R4[R4.a0>0.9].coef.mean()),
    n_alpha0_gt_0p9=int(len(R4[R4.a0>0.9])))
(RES/'summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps({k:summary[k] for k in
    ['fit_slope','fit_slope_ci95','fit_intercept','r2','n_cells',
     'irreversible_mean_coef','irreversible_sd_coef','n_irreversible']}, indent=1))
