# notebook cell 62
import json, pathlib, pandas as pd
RES4 = pathlib.Path(BASE)/'results'/'compute_curve'; RES4.mkdir(parents=True, exist_ok=True)

# one more depth, with a guard so a runaway compile does not eat the session
import signal
class TO(Exception): pass
def _h(s,f): raise TO()
signal.signal(signal.SIGALRM, _h); signal.alarm(900)
try:
    n,t,res = compile_pl(pacman_k(7))
    rowsE4.append(dict(k=7, nodes=n, compile_s=t, p_safe=res['safe_next']))
    print(f'k=7  nodes {n}  compile {t:.1f}s')
except TO:
    print('k=7 exceeded 900s — record as >900s, which is itself the point')
except Exception as e:
    print('k=7 failed:', type(e).__name__, str(e)[:80])
finally:
    signal.alarm(0)

df4 = pd.DataFrame(rowsE4)
df4['node_ratio'] = df4.nodes / df4.nodes.shift(1)
df4['time_ratio'] = df4.compile_s / df4.compile_s.shift(1)
df4.to_csv(RES4/'pacman_depth_curve.csv', index=False)

import numpy as np
b = np.polyfit(df4.k, np.log(df4.nodes), 1)
summary4 = dict(
    encoding='PLS pacman shield (examples/train_a_policy/data/pacman_ghosts.pl), '
             'extended to k-step lookahead in the same style',
    k_range=[int(df4.k.min()), int(df4.k.max())],
    nodes=df4.nodes.tolist(), compile_seconds=df4.compile_s.tolist(),
    growth_base=float(np.exp(b[0])),
    fit=f'nodes ~ {np.exp(b[1]):.1f} * {np.exp(b[0]):.2f}^k',
    pls_table1_reference=dict(nodes=[116,1073,8246,373676], k=[1,2,3,4],
                              compile_s=[0.29,None,None,15.94]),
    note='node count is machine-independent and is the primary measure; '
         'wall-clock is reported only as ratios within one session, since '
         'Colab hardware is shared',
)
(RES4/'summary.json').write_text(json.dumps(summary4, indent=1))
print('\n', df4.to_string(index=False))
print('\nfit:', summary4['fit'])
