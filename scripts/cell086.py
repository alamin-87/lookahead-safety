# notebook cell 86
D = Runner('e1_deployed_gate').frame()
D = D[D.slope.notna()].copy()
D['regime'] = np.where(D.r == 0.0, 'irreversible', 'recoverable')
D['pred']   = np.where(D.r == 0.0, 1.0, 1.0/D.k)

print(f"{'states':>7}{'regime':>14}{'k':>3}{'slope':>9}{'theory':>8}{'excess':>9}")
for _, x in D.sort_values(['states','regime','k']).iterrows():
    print(f"{x.states:>7.0f}{x.regime:>14}{x.k:>3.0f}{x.slope:>9.3f}"
          f"{x.pred:>8.3f}{x.slope-x.pred:>+9.3f}")

print(f"\n{'k':>3}{'regime':>14}{'n':>4}{'mean slope':>12}{'theory':>8}   sizes")
for k in (1,2,3):
    for reg in ('irreversible','recoverable'):
        s = D[(D.k==k) & (D.regime==reg)]
        if len(s):
            print(f"{k:>3}{reg:>14}{len(s):>4}{s.slope.mean():>12.3f}"
                  f"{s.pred.iloc[0]:>8.3f}   {sorted(s.states.astype(int))}")

print("\nsize dependence (is the slope flat as the MDP grows?):")
for reg in ('irreversible','recoverable'):
    for k in (1,2,3):
        s = D[(D.k==k)&(D.regime==reg)].sort_values('states')
        if len(s) >= 3:
            print(f"  {reg:<14} k={k}: " +
                  "  ".join(f"{int(a)}st {b:.3f}" for a,b in zip(s.states, s.slope)))

pathlib.Path(f'{BASE}/results/deployed_gate').mkdir(parents=True, exist_ok=True)
D.to_csv(f'{BASE}/results/deployed_gate/slopes.csv', index=False)
print('\nsaved')
