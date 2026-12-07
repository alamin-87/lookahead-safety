import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3, section4_trap as TR

def base_floor(P,U,d,pi,k):
    g = np.nonzero((d>=1)&(d<=k))[0]
    if len(g)==0: return None
    return min(sum(pi[s,a]*P[s,a,d>d[s]].sum() for a in range(P.shape[1])) for s in g)

print('BASE-POLICY ascent floor (the definition in section 2):')
P,U,pi,mu = TR.trap_family(k=2); d=GL.distances(P,U)
print(f'  trapping family k=2 : {base_floor(P,U,d,pi,2):.4f}   <- table prints 0')
P,U,pi,mu = TR.trap_family(k=3); d=GL.distances(P,U)
print(f'  trapping family k=3 : {base_floor(P,U,d,pi,3):.4f}   <- table prints 0')
for k in (2,3):
    P,U,pi = T3.grid3_r(9,0.25,0.30)
    d=GL.distances(P,U)
    print(f'  three-action grid k={k}: {base_floor(P,U,d,pi,k):.4f}   <- table prints 0')
