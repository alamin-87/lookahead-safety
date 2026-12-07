import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL
B,G2,G1,U = 0,1,2,3
P = np.zeros((4,2,4))
P[B,:,G2]=1.0
P[G2,0,G1]=.5; P[G2,0,B]=.5
P[G2,1,G1]=.1; P[G2,1,B]=.9
P[G1,0,U]=.5;  P[G1,0,B]=.5
P[G1,1,U]=.1;  P[G1,1,B]=.9
P[U,:,U]=1.0
Uset={U}; pi=np.tile([.5,.5],(4,1)); k=2
d=GL.distances(P,Uset); gated=[G2,G1]
print('ascent floor b (base policy), descent floor qhat:')
b=np.inf; q=np.inf
for s in gated:
    up = sum(pi[s,a]*P[s,a,d>d[s]].sum() for a in range(2))
    dn = sum(pi[s,a]*P[s,a,d<d[s]].sum() for a in range(2))
    print(f'  state {s} d={d[s]}: ascend {up:.3f}  descend {dn:.3f}')
    b=min(b,up); q=min(q,dn)
print(f'  b = {b:.3f}   qhat = {q:.3f}')
print()
print('(A1): is there a non-descending action at each gated state?')
for s in gated:
    for a in range(2):
        desc = P[s,a,d<d[s]].sum()
        print(f'  state {s} action {a}: Pr[d decreases] = {desc:.3f}'
              f'  -> {"DESCENDING" if desc>0 else "non-descending"}')
print('  => (A1) FAILS: every action at every gated state is descending.')
print()
print('(A3): under M_S (suppress every descending action by 1/S) ...')
print('  every action is descending, so all gates equal 1/S, so M_S = base policy.')
for s in gated:
    r = P[s,:,:][:, d>=k].sum(axis=1) @ pi[s]
    print(f'  from state {s}: Pr[reach level >= k in one step] = {r:.3f}')
print('  => (A3) holds with l=1, beta=0.7, free of S.')
