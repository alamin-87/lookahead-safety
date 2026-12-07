"""The clause-(ii) gate defined directly by its lookup table:
G(s,a) = 1 if the signature (d_a, h) of (s,a)'s OWN k-step tree is in the
boosted set, else 1/S.  Well defined because the two signature sets are
disjoint.  Reads nothing about the other actions at s."""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3

def sig(P,d,h,s,a):
    return (1+int(d[np.nonzero(P[s,a])[0]].min()), round(float(h[s,a]),12))

def boosted_set(P,U,d,k,h):
    _,inU=GL._PU_inU(P,U); B=set()
    for s in np.nonzero((d>=1)&(d<=k)&~inU)[0]:
        mn=h[s].min()
        for a in range(P.shape[1]):
            if h[s,a]<=mn: B.add(sig(P,d,h,s,a))
    return B

def pol(P,U,pi,d,k,S,h,B):
    _,inU=GL._PU_inU(P,U); p=pi.copy()
    for s in np.nonzero((d>=1)&(d<=k)&~inU)[0]:
        g=np.array([1.0 if sig(P,d,h,s,a) in B else 1.0/S
                    for a in range(P.shape[1])])
        w=g*pi[s]
        if w.sum()>0: p[s]=w/w.sum()
    return p

def req(P,U,pi,d,k,mu,T,eta,h,B,mdp):
    lo,hi=1.0,1e12
    f=lambda S: GL.viol_fixed(P,U,pol(P,U,pi,d,k,S,h,B),mu,T,mdp)
    if f(hi)>eta: return np.inf
    for _ in range(50):
        m=np.sqrt(lo*hi); lo,hi=(m,hi) if f(m)>eta else (lo,m)
    return hi

for nm,o in (('grid_r 7x7 r=.25 p=.30', T3.grid_r(7,0.25,0.30)),
             ('grid_r 9x9 r=.25 p=.30', T3.grid_r(9,0.25,0.30))):
    P,U,pi=o[0],o[1],o[2]; d=GL.distances(P,U); mdp=GL.compile_mdp(P,U)
    mu=np.zeros(P.shape[0]); mu[0]=1.0
    print(f'{nm}   eta=1e-3, slope over T=1000->2000')
    print(f'{"k":>3}{"optimal":>11}{"clause-(ii) gate":>18}{"bang-bang":>12}')
    for k in (1,2,3):
        h=GL.khazard(P,U,k); B=boosted_set(P,U,d,k,h)
        f=lambda x:(x[1]-x[0])/np.log(2)
        a=[np.log(GL.required_S(P,U,pi,d,k,mu,T,1e-3,'optimal',mdp=mdp)) for T in (1000,2000)]
        b=[np.log(req(P,U,pi,d,k,mu,T,1e-3,h,B,mdp)) for T in (1000,2000)]
        c=[np.log(T3.required_S_bb(P,U,pi,d,k,mu,T,1e-3,mdp=mdp)) for T in (1000,2000)]
        print(f'{k:3d}{f(a):11.4f}{f(b):18.4f}{f(c):12.4f}')
    print()
