"""Recount: in how many gated decisions does the optimum boost a single action?"""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3

def singleton_count(P,U,pi,k,S,T=400):
    nS,nA,_ = P.shape
    d = GL.distances(P,U); mdp = GL.compile_mdp(P,U); inU = mdp[3]
    gated = np.nonzero((d>=1)&(d<=k)&~inU)[0]
    if len(gated)==0: return 0,0
    V = np.zeros(nS)
    for _ in range(T):
        Q = GL._step(V,mdp); Vn = np.einsum('sa,sa->s',pi,Q)
        for s in gated:
            o = np.argsort(Q[s]); best=np.inf
            for j in range(1,nA+1):
                w=np.full(nA,1/S); w[o[:j]]=1.0
                best=min(best,(w*pi[s]*Q[s]).sum()/(w*pi[s]).sum())
            Vn[s]=best
        Vn[inU]=0.0; V=Vn
    Q = GL._step(V,mdp); sing=0
    for s in gated:
        o=np.argsort(Q[s]); best=np.inf; bj=None
        for j in range(1,nA+1):
            w=np.full(nA,1/S); w[o[:j]]=1.0
            v=(w*pi[s]*Q[s]).sum()/(w*pi[s]).sum()
            if v<best: best,bj=v,j
        sing += (bj==1)
    return sing, len(gated)

for S in (10.,100.,1e4):
    tot=s_tot=0; rows=[]
    for n in (7,9):
        for r in (0.25,0.45):
            P,U,pi = T3.grid3_r(n,r,0.30)
            for k in (2,3):
                a,b = singleton_count(P,U,pi,k,S)
                if b==0: continue
                rows.append(f'n={n} r={r} k={k}: {a}/{b}')
                s_tot+=a; tot+=b
    print(f'S={S:<8.0e} POOLED {s_tot} of {tot}   ({100*s_tot/tot:.1f}%)   ' + ' | '.join(rows))
print()
print('paper says: 580 of 588')
