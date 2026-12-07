import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3, e1_chain as E

def tau(P,U,pi,k,mu):
    d=GL.distances(P,U); blind=d>k
    if not blind.any(): return float('nan')
    Pb=np.einsum('sa,sat->st',pi,P); idx=np.nonzero(blind)[0]
    A=np.eye(len(idx))-Pb[np.ix_(idx,idx)]
    t=np.linalg.solve(A,np.ones(len(idx)))
    s0=int(np.argmax(mu))
    return float(t[list(idx).index(s0)]) if s0 in idx else float('nan')

print('(a) three-action arrival time and the rescaled window:')
for n in (7,9):
    for r,pa in ((0.25,0.30),(0.45,0.40)):
        P,U,pi=T3.grid3_r(n,r,pa); mu=np.zeros(P.shape[0]); mu[0]=1.0
        for k in (2,3):
            t=tau(P,U,pi,k,mu)
            if not np.isnan(t):
                print(f'   grid3_r {n}x{n} r={r} p={pa} k={k}: tau={t:6.2f}  160*tau={160*t:8.0f}')
print()
print('(b) two-action (clause-(ii) instances) arrival time at k=1:')
for n in (7,9):
    P,U,pi=T3.grid_r(n,0.25,0.30); mu=np.zeros(P.shape[0]); mu[0]=1.0
    t=tau(P,U,pi,1,mu); print(f'   grid_r {n}x{n} r=0.25: tau={t:8.2f}  160*tau={160*t:10.0f}')
print()
print('(c) chain bang-bang ascent floor at FINITE S:')
for r in (0.30,0.45,0.60):
    P,U,pi=E.build_chain(30,r,0.6,0.5); d=GL.distances(P,U); k=2
    h=GL.khazard(P,U,k); g=np.nonzero((d>=1)&(d<=k))[0]
    out=[]
    for S in (10.,1e3,1e9):
        f=np.inf
        for s in g:
            w=np.full(P.shape[1],1.0/S); w[int(np.argmin(h[s]))]=1.0
            w=w*pi[s]; w=w/w.sum()
            f=min(f,sum(w[a]*P[s,a,d>d[s]].sum() for a in range(P.shape[1])))
        out.append(f'S={S:.0e}:{f:.4f}')
    print(f'   r={r}: ' + '  '.join(out))
print()
print('(d) 7x7 three-action at k=2, ties and collisions:')
def sig(P,d,h,s,a): return (1+int(d[np.nonzero(P[s,a])[0]].min()), round(float(h[s,a]),10))
for r,pa in ((0.25,0.30),(0.45,0.40)):
    P,U,pi=T3.grid3_r(7,r,pa); d=GL.distances(P,U); h=GL.khazard(P,U,2)
    _,inU=GL._PU_inU(P,U)
    g=[s for s in np.nonzero((d>=1)&(d<=2)&~inU)[0] if h[s].max()-h[s].min()>0]
    B,Sp=set(),set(); ties=0; bh=0
    for s in g:
        am=int(np.argmin(h[s]))
        if (h[s]==h[s].min()).sum()>1: ties+=1
        if h[s,am]>0: bh+=1
        B.add(sig(P,d,h,s,am))
        for a in range(3):
            if a!=am: Sp.add(sig(P,d,h,s,a))
    print(f'   7x7 r={r} p={pa} k=2: {len(g)} discriminating, {ties} ties, '
          f'{len(B&Sp)} collisions, boosted carries hazard {bh}/{len(g)}')
