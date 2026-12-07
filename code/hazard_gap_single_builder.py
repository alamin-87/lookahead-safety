"""Rebuild the hazard-gap table from ONE builder at ONE size."""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3
print('grid_r (two-action), 9x9, k=3, median hazard gap by level')
print(f'{"r":>6}{"p_adv":>8}{"d=1":>12}{"d=2":>12}{"d=3":>12}{"d1/d3":>9}')
for r in (0.25,0.45):
    for pa in (0.20,0.30,0.40,0.60):
        o=T3.grid_r(9,r,pa); P,U,pi=o[0],o[1],o[2]
        d=GL.distances(P,U); h=GL.khazard(P,U,3)
        g=[float(np.median([h[s].max()-h[s].min() for s in np.nonzero(d==lv)[0]]))
           for lv in (1,2,3)]
        print(f'{r:6.2f}{pa:8.2f}{g[0]:12.3e}{g[1]:12.3e}{g[2]:12.3e}'
              f'{g[0]/g[2] if g[2]>0 else float("inf"):9.1f}')
