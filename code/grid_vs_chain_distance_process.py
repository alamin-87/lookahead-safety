"""Do the grid and the chain induce the same distance process?
If every gated state of a grid has the same (down, stay, up) triple, the
measured quantity cannot see the two-dimensionality."""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_grid_gate as G, section6_4_three_action as T3, e1_chain as E

def triples(P,U,pi,k):
    d = GL.distances(P,U)
    out = {}
    for s in np.nonzero((d>=1)&(d<=k))[0]:
        dn = sum(pi[s,a]*P[s,a,d<d[s]].sum() for a in range(P.shape[1]))
        up = sum(pi[s,a]*P[s,a,d>d[s]].sum() for a in range(P.shape[1]))
        out.setdefault((round(dn,6),round(1-dn-up,6),round(up,6)),[]).append(int(d[s]))
    return out

for name,b in (('grid_r 9x9 r=.25 p=.30', lambda: T3.grid_r(9,0.25,0.30)),
               ('grid_r 9x9 r=.45 p=.40', lambda: T3.grid_r(9,0.45,0.40))):
    P,U,pi,mu = G.coerce(b())
    t = triples(P,U,pi,4)
    print(f'{name}: {len(t)} distinct (down,stay,up) triple(s) over gated states')
    for trip,lv in t.items(): print(f'    {trip}  at levels {sorted(set(lv))}')

P,U,pi = E.build_chain(30,0.25,0.6,0.5)
t = triples(P,U,pi,4)
print(f'chain H=30 r=.25: {len(t)} distinct triple(s)')
for trip,lv in t.items(): print(f'    {trip}  at levels {sorted(set(lv))}')
