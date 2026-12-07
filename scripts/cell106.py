# notebook cell 106
import json, pathlib, pandas as pd
d = pathlib.Path(BASE)/'results'/'e1_gate_shapes'
a = json.loads((d/'eef5f79282c5.json').read_text())
b = json.loads((d/'eef5f79282c5 (1).json').read_text())
print('cfg identical:', a['cfg'] == b['cfg'], a['cfg'])
for k in ('pls','expo','opt'):
    va, vb = a['result'].get(k), b['result'].get(k)
    same = (va is not None and vb is not None and abs(va-vb) < 1e-9)
    print(f'  {k:>5}: {va}  vs  {vb}   {"same" if same else "DIFFER"}')
print('\nwhen:', a.get('when'), '|', b.get('when'))
