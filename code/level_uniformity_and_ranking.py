"""(i) break level-uniformity only, keep one ratio within each level;
   (ii) does the optimum's ranking agree with the hazard ranking?"""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3

P,U,pi=T3.grid3_r(9,0.25,0.30); d=GL.distances(P,U); mdp=GL.compile_mdp(P,U)
mu=np.zeros(P.shape[0]); mu[0]=1.0; _,inU=GL._PU_inU(P,U)

def pol_lvl(k,S,h,fac):
    pol=pi.copy()
    for s in np.nonzero((d>=1)&(d<=k)&~inU)[0]:
        if h[s].max()-h[s].min()<=0: continue
        r = S*fac if d[s]==1 else S
        w=np.full(P.shape[1],1.0/r); w[int(np.argmin(h[s]))]=1.0
        w=w*pi[s]; pol[s]=w/w.sum()
    return pol

def req(k,h,fac):
    lo,hi=1.0,1e12
    f=lambda S: GL.viol_fixed(P,U,pol_lvl(k,S,h,fac),mu,T,mdp)
    for T in (0,): pass
    return None

def slope(k,fac):
    h=GL.khazard(P,U,k); out=[]
    for T in (1000,2000):
        lo,hi=1.0,1e12
        f=lambda S: GL.viol_fixed(P,U,pol_lvl(k,S,h,fac),mu,T,mdp)
        if f(hi)>1e-3: return float('nan')
        for _ in range(50):
            m=np.sqrt(lo*hi); lo,hi=(m,hi) if f(m)>1e-3 else (lo,m)
        out.append(np.log(hi))
    return (out[1]-out[0])/np.log(2)

print('Break level-uniformity only (level-1 ratio multiplied by a factor):')
print(f'{"factor":>8}{"k=2":>9}{"k=3":>9}')
for fac in (1,10,1000):
    print(f'{fac:>8}{slope(2,fac):9.3f}{slope(3,fac):9.3f}')
print('   (1/k = 0.500 and 0.333)')
print()
print('Does the optimum rank by hazard?  (value iteration to a fixed point, S=1e4)')
for k in (2,3):
    h=GL.khazard(P,U,k); g=np.nonzero((d>=1)&(d<=k)&~inU)[0]
    V=np.zeros(P.shape[0]); S=1e4
    for _ in range(3000):
        Q=GL._step(V,mdp); Vn=np.einsum('sa,sa->s',pi,Q)
        for s in g:
            o=np.argsort(Q[s]); best=np.inf
            for j in range(1,P.shape[1]+1):
                w=np.full(P.shape[1],1/S); w[o[:j]]=1.0
                best=min(best,(w*pi[s]*Q[s]).sum()/(w*pi[s]).sum())
            Vn[s]=best
        Vn[inU]=0.0; V=Vn
    Q=GL._step(V,mdp)
    dis=sum(1 for s in g if int(np.argmin(Q[s]))!=int(np.argmin(h[s])))
    print(f'  k={k}: argmin Q differs from argmin h at {dis} of {len(g)} gated states')
