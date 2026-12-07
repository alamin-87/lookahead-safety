# notebook cell 48
print("irreversible cells, by H and p:")
for H in sorted(irr2.H.unique()):
    g = irr2[irr2.H == H].sort_values('p')
    print(f"  H={H:.0f}  mean {g.coef.mean():.3f}  sd {g.coef.std():.3f}  n={len(g)}")
    print(f"        p:    " + " ".join(f"{v:.2f}" for v in g.p))
    print(f"        coef: " + " ".join(f"{v:.2f}" for v in g.coef))

# does coef depend on p within the irreversible cells?
from scipy.stats import pearsonr
r_, pv = pearsonr(irr2.p, irr2.coef)
print(f"\ncorr(coef, p) among irreversible cells: r={r_:+.3f}  p={pv:.3f}")
print(f"corr(coef, n_points):                  "
      f"r={pearsonr(irr2.n, irr2.coef)[0]:+.3f}")

# fill the gap in alpha_0 between 0.25 and 0.45
gap_cfgs = [dict(H=H, W=4, r=r, p=p) for H in (6,8)
            for r in (0.05, 0.08, 0.10, 0.12)
            for p in (0.28, 0.40)]
run = Runner('e1_alpha')
for cfg in gap_cfgs:
    with run.job(cfg) as job:
        if job.skipped: continue
        job.result = measure_cell(**cfg)
print(f"\nsweep done; total cells in store: {len(run.frame())}")
