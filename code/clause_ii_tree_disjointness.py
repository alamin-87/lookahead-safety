"""Can ANY function of (s,a)'s own k-step tree reproduce the bang-bang ranking?
It can iff no tree appears both as an argmin (at some gated state) and as a
non-argmin (at another).  Summarise each tree by (d_a, h) -- two quantities a
function of the tree can read -- and test disjointness."""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3

def d_action(P,d,s,a):
    return 1 + int(d[np.nonzero(P[s,a])[0]].min())

for nm,o in (('grid_r 7x7 r=.25 p=.30', T3.grid_r(7,0.25,0.30)),
             ('grid_r 9x9 r=.25 p=.30', T3.grid_r(9,0.25,0.30)),
             ('grid3_r 9x9 r=.25 p=.30', T3.grid3_r(9,0.25,0.30))):
    P,U,pi=o[0],o[1],o[2]; d=GL.distances(P,U)
    _,inU=GL._PU_inU(P,U)
    print(nm, f'(nA={P.shape[1]})')
    for k in (1,2,3):
        h=GL.khazard(P,U,k)
        boost,supp=set(),set()
        for s in np.nonzero((d>=1)&(d<=k)&~inU)[0]:
            mn=h[s].min()
            for a in range(P.shape[1]):
                key=(d_action(P,d,s,a), round(float(h[s,a]),12))
                (boost if h[s,a]<=mn else supp).add(key)
        clash=boost&supp
        print(f'  k={k}: {len(boost)} boosted signatures, {len(supp)} suppressed, '
              f'{len(clash)} in BOTH -> '
              + ('separable, a clause-(ii) gate exists' if not clash
                 else 'NOT separable by (d_a,h)'))
        if clash: print(f'      clashing signatures: {sorted(clash)[:4]}')
