# notebook cell 97
BASE = '.'
import sys, json, pathlib
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import numpy as np, pandas as pd
from runner import Runner

rge = Runner('e1_gate_shapes')
G = rge.frame()
print('cells:', len(G), '  failures:', len(rge.failures()))
G = G[G.opt.notna()].copy()
G['theory'] = np.where(G.regime=='irrev', 1.0, 1.0/G.k)

bad = G[(G.pls < G.opt*0.999) | (G.expo < G.opt*0.999)]
print(f"slopes below the optimal mechanism (should be 0): {len(bad)}")

print(f"\n{'regime':>7}{'states':>7}{'k':>3}{'PLS':>9}{'exp':>9}{'optimal':>9}{'theory':>8}")
for _, x in G.sort_values(['regime','states','k']).iterrows():
    print(f"{x.regime:>7}{x.states:>7.0f}{x.k:>3.0f}{x.pls:>9.3f}{x.expo:>9.3f}"
          f"{x.opt:>9.3f}{x.theory:>8.3f}")

print(f"\n{'regime':>7}{'k':>3}{'PLS':>8}{'exp':>8}{'opt':>8}{'theory':>8}{'n':>4}")
for reg in ('irrev','recov'):
    for k in (1,2,3):
        s = G[(G.regime==reg)&(G.k==k)]
        if len(s): print(f"{reg:>7}{k:>3}{s.pls.mean():>8.3f}{s.expo.mean():>8.3f}"
                         f"{s.opt.mean():>8.3f}{s.theory.iloc[0]:>8.3f}{len(s):>4}")
G.to_csv(f'{BASE}/results/deployed_gate/gate_shapes.csv', index=False)
print('\nsaved')
