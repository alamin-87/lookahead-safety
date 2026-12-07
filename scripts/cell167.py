# notebook cell 167
# do Section 6.4's per-level numbers trace to the stored file?
import pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path('.')
RES  = ROOT/'results'/'deployed_gate'
pd.set_option('display.width', 200)

d = pd.read_csv(RES/'per_level_sigma.csv')
print('='*76); print('per_level_sigma.csv in full'); print('='*76)
print(d.to_string(index=False))
print('\ndepths present:', sorted(d.k.unique()), '  gates:', sorted(d.gate.unique()))

print('\n' + '='*76); print('per gate: the quoted sigmas, and the imbalance'); print('='*76)
QUOTED = {'pls': [2729, 5.23, 1.18], 'expo': [1740, 8.46, 1.25],
          'exponential': [1740, 8.46, 1.25], 'bangbang': [31.9]*3,
          'bang-bang': [31.9]*3, 'bb': [31.9]*3}
for (g, k), s in d.groupby(['gate', 'k']):
    s = s.sort_values('level')
    sig = s.sigma.values
    prod, mx = float(np.prod(sig)), float(sig.max())
    gm  = prod ** (1.0/len(sig))
    print(f'\n{g}, k={k}  ({len(sig)} levels)')
    print(f'  sigma by level : ' + ', '.join(f'{v:.4g}' for v in sig))
    print(f'  S column       : ' + ', '.join(f'{v:.6g}' for v in s.S.unique()))
    print(f'  product        : {prod:.6g}    max : {mx:.6g}')
    print(f'  geometric mean : {gm:.6g}')
    print(f'  imbalance S/(prod)^(1/k), with S = max : {mx/gm:.4g}')
    print(f'                            with S column: '
          f'{s.S.iloc[0]/gm:.4g}')
    q = QUOTED.get(str(g).lower())
    if q and len(q) == len(sig):
        ok = all(abs(a-b) <= max(5e-3, 5e-4*abs(b)) for a, b in zip(sig, q))
        print(f'  matches the prose {q}: {"yes" if ok else "NO"}')
        if not ok:
            print('    stored vs prose: ' +
                  ', '.join(f'{a:.4g} vs {b:g}' for a, b in zip(sig, q)))

print('\n' + '='*76)
print('prose quotes imbalances at k=2 as well; if k=2 is absent above, where is it?')
print('='*76)
gs = pd.read_csv(RES/'gate_shapes.csv')
print('gate_shapes.csv columns:', list(gs.columns))
print(gs.to_string(index=False))
