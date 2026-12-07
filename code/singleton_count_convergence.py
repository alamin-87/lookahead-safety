import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3

def count(P,U,pi,k,S,T):
    nS,nA,_=P.shape; d=GL.distances(P,U); mdp=GL.compile_mdp(P,U); inU=mdp[3]
    g=np.nonzero((d>=1)&(d<=k)&~inU)[0]
    if len(g)==0 or (d>k).sum()==0: return None
    V=np.zeros(nS)
    for _ in range(T):
        Q=GL._step(V,mdp); Vn=np.einsum('sa,sa->s',pi,Q)
        for s in g:
            o=np.argsort(Q[s]); best=np.inf
            for j in range(1,nA+1):
                w=np.full(nA,1/S); w[o[:j]]=1.0
                best=min(best,(w*pi[s]*Q[s]).sum()/(w*pi[s]).sum())
            Vn[s]=best
        Vn[inU]=0.0; V=Vn
    Q=GL._step(V,mdp); c=0
    for s in g:
        o=np.argsort(Q[s]); best=np.inf; bj=None
        for j in range(1,nA+1):
            w=np.full(nA,1/S); w[o[:j]]=1.0
            v=(w*pi[s]*Q[s]).sum()/(w*pi[s]).sum()
            if v<best: best,bj=v,j
        c+=(bj==1)
    return c,len(g),s

print('Singleton counts: convergence in sweeps, both candidate pools')
POOLS={'all p=0.30':[(7,.25,.30),(7,.45,.30),(9,.25,.30),(9,.45,.30)],
       "table's own":[(7,.25,.30),(7,.45,.40),(9,.25,.30),(9,.45,.40)]}
for nm,cfg in POOLS.items():
    for S in (10.,1e4):
        line=[]
        for T in (400,1600,6400):
            tot=sg=0
            for (n,r,pa) in cfg:
                P,U,pi=T3.grid3_r(n,r,pa)
                for k in (2,3):
                    res=count(P,U,pi,k,S,T)
                    if res is None: continue
                    sg+=res[0]; tot+=res[1]
            line.append(f'{T}sw:{sg}/{tot}')
        print(f'  {nm:14s} S={S:<8.0e} ' + '   '.join(line))

print()
print('Three-action grid: how many gated states have NO ascending action?')
for n in (7,9):
    P,U,pi=T3.grid3_r(n,0.25,0.30); d=GL.distances(P,U)
    for k in (2,3):
        g=np.nonzero((d>=1)&(d<=k))[0]
        none=sum(1 for s in g if all(P[s,a,d>d[s]].sum()==0 for a in range(3)))
        print(f'  n={n} k={k}: {none} of {len(g)} have none  -> {len(g)-none} DO have one')
