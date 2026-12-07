# notebook cell 44
import json, pathlib

RES = pathlib.Path(BASE) / 'results' / 'horizon_law'
RES.mkdir(parents=True, exist_ok=True)

# 1. the figure, in both formats, in results/ as well as figures/
for d in [RES, pathlib.Path(BASE)/'figures']:
    fig.savefig(d/'f1_horizon_law.pdf', bbox_inches='tight')
    fig.savefig(d/'f1_horizon_law.png', dpi=200, bbox_inches='tight')

# 2. the data behind every panel, so the figure is reproducible without rerunning
R2f.to_csv(RES/'panel_a_cells.csv', index=False)
Q.to_csv(RES/'panel_a_exponents.csv', index=False)

rows_b=[]
for _, x in Q.head(5).iterrows():
    for T, m, gpc, cyc in cycle_stats(int(x.H), 4, x.r, x.p, Ts=tuple(Ts)):
        rows_b.append(dict(H=x.H, r=x.r, p=x.p, T=T, m_k=m,
                           gated_per_cycle=gpc, cycle_len=cyc))
pd.DataFrame(rows_b).to_csv(RES/'panel_b_cycles.csv', index=False)

rows_c=[]
for _, x in Q.head(6).iterrows():
    P,U,pi = wide_chain(int(x.H),4,x.r,x.p); nS=P.shape[0]
    gated, blind, _ = gated_sets(P,U,nS,2,2)
    s0 = absorption_sigma(P,U,pi,nS,2,gated)
    for T in Ts:
        pol = optimal_policy(P,U,pi,nS,2,T,2,50.0)
        sk = absorption_sigma(P,U,pol[0],nS,2,gated)
        rows_c.append(dict(H=x.H, r=x.r, p=x.p, T=T,
                           sigma0_max=max(s0.values()),
                           sigmak_min=min(sk.values()),
                           log_term=lg(min(sk.values()))/lg(max(s0.values()))))
pd.DataFrame(rows_c).to_csv(RES/'panel_c_logterms.csv', index=False)

# 3. the headline numbers the paper quotes
summary = dict(
    fit_slope=float(sl), fit_intercept=float(ic),
    fit_slope_ci95=float(1.96*se),
    theory_slope=-1.0, theory_intercept=1.0,
    r2=float(1-((C-(sl*A+ic))**2).sum()/((C-C.mean())**2).sum()),
    n_cells=int(len(R2f)),
    irreversible_mean_coef=float(irr.coef.mean()), n_irreversible=int(len(irr)),
    alpha0_gt_0p9_mean_coef=float(R2f[R2f.a0>0.9].coef.mean()),
    n_alpha0_gt_0p9=int(len(R2f[R2f.a0>0.9])),
    alpha_k_mean=float(Q.ak.mean()), alpha_k_sd=float(Q.ak.std()),
    panel_b_worst_last_step_change_pct=float(100*max(tail)),
    panel_c_worst_deviation=float(max(spread)),
    mean_abs_dev_coef_vs_gap=float(np.mean(np.abs(Q.coef-Q.gap))),
)
(RES/'summary.json').write_text(json.dumps(summary, indent=1))

print('saved to', RES)
for f in sorted(RES.iterdir()):
    print(f'  {f.name:<28}{f.stat().st_size:>9,} bytes')
print()
print(json.dumps(summary, indent=1))
