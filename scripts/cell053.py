# notebook cell 53
import json, pathlib
RES = pathlib.Path(BASE)/'results'/'horizon_law'
RES.mkdir(parents=True, exist_ok=True)

# per-cell table with the pre-registered filter and each slope's own precision
P_.to_csv(RES/'endpoints_with_se.csv', index=False)
R5.to_csv(RES/'all_cells.csv', index=False)

def wmean(sub):
    w = 1/sub.se.values**2
    return (float(np.sum(w*sub.coef.values)/w.sum()), float(np.sqrt(1/w.sum())))

lo_m, lo_s = wmean(P_[P_.a0 <= 0.05])
hi_m, hi_s = wmean(P_[P_.a0 >= 0.90])
t, pv = ttest_ind(P_[P_.a0<=0.05].coef, P_[P_.a0>=0.90].coef, equal_var=False)

result = dict(
    claim='horizon exponent = alpha_k - alpha_0, with alpha_k = 1',
    filter='cells with m(T=1500) >= 0.999 and at least 18 fitted points',
    estimator='inverse-variance weighted mean of per-cell OLS slopes',
    n_cells_total=int(len(R5)), n_cells_after_filter=int(len(P_)),
    irreversible=dict(definition='alpha_0 <= 0.05', n=int((P_.a0<=0.05).sum()),
                      weighted_mean=lo_m, ci95=1.96*lo_s,
                      unweighted_mean=float(P_[P_.a0<=0.05].coef.mean()),
                      unweighted_sd=float(P_[P_.a0<=0.05].coef.std()),
                      theory=1.0, inside_ci=bool(abs(lo_m-1.0) <= 1.96*lo_s)),
    recoverable=dict(definition='alpha_0 >= 0.90', n=int((P_.a0>=0.90).sum()),
                     weighted_mean=hi_m, ci95=1.96*hi_s,
                     unweighted_mean=float(P_[P_.a0>=0.90].coef.mean()),
                     unweighted_sd=float(P_[P_.a0>=0.90].coef.std()),
                     theory=0.0, inside_ci=bool(abs(hi_m-0.0) <= 1.96*hi_s)),
    separation=dict(difference=lo_m-hi_m, welch_t=float(t), p_value=float(pv),
                    theory=1.0),
    supporting=dict(alpha_k_mean=1.059, alpha_k_sd=0.051,
                    log_term_max_deviation=0.0,
                    cycle_length_last_step_change_pct=1.66),
    caveat=('Endpoints are robust. The slope of the interpolation is NOT: '
            'estimates ranged from -0.26 to -1.22 across instance filters, '
            'so linearity in alpha_0 is consistent with the data but not claimed.'),
)
(RES/'result_horizon_law.json').write_text(json.dumps(result, indent=1))

print(json.dumps(result, indent=1))
print('\nfiles in', RES)
for f in sorted(RES.iterdir()):
    print(f'  {f.name:<32}{f.stat().st_size:>9,} bytes')
