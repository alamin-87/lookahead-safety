"""Is there a gate satisfying Definition 1(ii) -- a function of (s,a)'s OWN
k-step tree -- that attains the rate?  The candidate: suppress a iff its own
k-step future can reach U at all, i.e. iff h(s,a) > 0.  No comparison across
actions, so clause (ii) holds."""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3

def pol_owntree(P,U,pi,d,k,S,h):
    """G = 1 if this action's own k-step future avoids U, else 1/S."""
    _,inU = GL._PU_inU(P,U); pol = pi.copy()
    for s in np.nonzero((d>=1)&(d<=k)&~inU)[0]:
        w = np.where(h[s] > 0, 1.0/S, 1.0) * pi[s]
        if w.sum() > 0: pol[s] = w/w.sum()
    return pol

def req(P,U,pi,d,k,mu,T,eta,h,mdp,Smax=1e12):
    lo,hi = 1.0,Smax
    f = lambda S: GL.viol_fixed(P,U,pol_owntree(P,U,pi,d,k,S,h),mu,T,mdp)
    if f(hi) > eta: return np.inf
    for _ in range(50):
        m=np.sqrt(lo*hi); lo,hi=(m,hi) if f(m)>eta else (lo,m)
    return hi

o = T3.grid_r(7,0.25,0.30); P,U,pi = o[0],o[1],o[2]
d = GL.distances(P,U); mdp = GL.compile_mdp(P,U)
mu = np.zeros(P.shape[0]); mu[0]=1.0
print(f'grid_r 7x7 r=0.25 p=0.30, nA={P.shape[1]}, eta=1e-3, T=1000->2000')
print(f'{"k":>3}{"optimal":>11}{"own-tree (ii)":>15}{"bang-bang":>12}')
for k in (1,2,3):
    h = GL.khazard(P,U,k)
    # how many gated states have a unique zero-hazard action?
    g = np.nonzero((d>=1)&(d<=k))[0]
    nz = sum(1 for s in g if (h[s]==0).sum()>=1)
    a=[np.log(GL.required_S(P,U,pi,d,k,mu,T,1e-3,'optimal',mdp=mdp)) for T in (1000,2000)]
    b=[np.log(req(P,U,pi,d,k,mu,T,1e-3,h,mdp)) for T in (1000,2000)]
    c=[np.log(T3.required_S_bb(P,U,pi,d,k,mu,T,1e-3,mdp=mdp)) for T in (1000,2000)]
    f=lambda x:(x[1]-x[0])/np.log(2)
    print(f'{k:3d}{f(a):11.4f}{f(b):15.4f}{f(c):12.4f}   '
          f'({nz}/{len(g)} gated states have a zero-hazard action)')
