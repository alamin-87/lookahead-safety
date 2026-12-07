# notebook cell 105
import json, pathlib, pandas as pd
R = pathlib.Path(BASE)/'results'
print('stored result files:\n')
for d in sorted(R.iterdir()):
    if d.is_dir():
        files = sorted(f.name for f in d.iterdir() if f.suffix in ('.csv','.json','.pdf','.png'))
        print(f'  {d.name}/')
        for f in files: print(f'      {f}')
print('\n--- the numbers §6.4 quotes, from the stored tables ---')
G = pd.read_csv(R/'deployed_gate'/'gate_shapes.csv')
V = pd.read_csv(R/'deployed_gate'/'value_gate.csv')
K = pd.read_csv(R/'deployed_gate'/'kstep_opt.csv')
for k in (1,2,3):
    g=G[(G.regime=='recov')&(G.k==k)]; v=V[V.k==k]; kk=K[K.k==k]
    print(f'  k={k}  PLS {g.pls.mean():.3f}  exp {g.expo.mean():.3f}  '
          f'Qsmooth {v.qgate.mean():.3f}  kstep {kk.kopt.mean():.3f}  opt {v.opt.mean():.3f}')
print('\nthese must match the §6.4 table exactly; if any differ, the paper is wrong')
