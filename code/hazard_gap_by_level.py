"""Median k-step hazard gap between actions, by level."""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_grid_gate as G, section6_4_three_action as T3

def gaps(P,U,pi,kw=3):
    d = GL.distances(P,U); h = GL.khazard(P,U,kw); out={}
    for lv in (1,2,3):
        g=[h[s].max()-h[s].min() for s in np.nonzero(d==lv)[0]]
        out[lv]=float(np.median(g)) if g else float('nan')
    return out

cases=[('grid_r n=7 r=.25 p=.30', lambda:T3.grid_r(7,0.25,0.30)),
       ('grid_r n=9 r=.45 p=.40', lambda:T3.grid_r(9,0.45,0.40)),
       ('reference_grid 9 r=.25 p=.6(default)', lambda:G.reference_grid(9,0.25)),
       ('reference_grid 9 r=.45 p=.2', lambda:G.reference_grid(9,0.45,0.2))]
for nm,b in cases:
    o=b(); P,U,pi=o[0],o[1],o[2]
    g=gaps(P,U,pi)
    r=g[1]/g[3] if g[3]>0 else float('inf')
    print(f'{nm:40s} d=1,2,3: {g[1]:.3e} {g[2]:.3e} {g[3]:.3e}   ratio d1/d3 = {r:.1f}')
print()
print('paper claims: 2.28e-1 6.52e-2 6.75e-3 (factor 34) and 2.92e-1 9.20e-2 1.60e-2 (factor 18)')
