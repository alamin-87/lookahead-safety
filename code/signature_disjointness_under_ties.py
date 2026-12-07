"""Signature disjointness under the code's OWN tie convention (np.argmin),
and whether the boosted action can itself carry hazard."""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3

def sig(P,d,h,s,a): return (1+int(d[np.nonzero(P[s,a])[0]].min()), round(float(h[s,a]),10))

for nm,o in (('grid_r 7x7 r=.25 p=.30',T3.grid_r(7,0.25,0.30)),
             ('grid_r 9x9 r=.25 p=.30',T3.grid_r(9,0.25,0.30)),
             ('grid3_r 9x9 r=.25 p=.30',T3.grid3_r(9,0.25,0.30)),
             ('grid3_r 9x9 r=.45 p=.40',T3.grid3_r(9,0.45,0.40))):
    P,U,pi=o[0],o[1],o[2]; d=GL.distances(P,U); _,inU=GL._PU_inU(P,U)
    print(nm, f'(nA={P.shape[1]})')
    for k in (2,3):
        h=GL.khazard(P,U,k)
        g=[s for s in np.nonzero((d>=1)&(d<=k)&~inU)[0] if h[s].max()-h[s].min()>0]
        if not g: print(f'  k={k}: vacuous'); continue
        B,Sp=set(),set(); ties=0; boosted_haz=0
        for s in g:
            am=int(np.argmin(h[s]))                      # the code's rule
            if (h[s]==h[s].min()).sum()>1: ties+=1
            if h[s,am]>0: boosted_haz+=1
            B.add(sig(P,d,h,s,am))
            for a in range(P.shape[1]):
                if a!=am: Sp.add(sig(P,d,h,s,a))
        cl=B&Sp
        print(f'  k={k}: {len(g)} discriminating states, {ties} with a tie at the min, '
              f'{len(cl)} colliding signature(s); boosted action carries hazard at '
              f'{boosted_haz}/{len(g)}')
