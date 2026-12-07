import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL

print('=== F2: Proposition 2 with a tie at the bottom, Q=(0,0,1) ===')
pi = np.full(3, 1/3.); Q = np.array([0.,0.,1.])
def val(idx, S):
    w = np.full(3, 1/S); w[list(idx)] = 1.0
    return (w*pi*Q).sum()/(w*pi).sum()
for S in (2.,1e2,1e4,1e8):
    a, b = val([0],S), val([0,1],S)
    print(f'  S={S:>9.0e}  v({{a1}})={a:.6e}  v({{a1,a2}})={b:.6e}  '
          f'ratio={a/b:.4f}  argmin={"{a1,a2}" if b<a else "{a1}"}')
print('  => the singleton is strictly SUBoptimal at every S. No S-dagger exists.')

print()
print('=== F3: trap family -- positive base-policy ascent floor, (A3) fails ===')
import section4_trap as TR
for k in (2,3):
    P,U,pi2,mu = TR.trap_family(k=k)
    d = GL.distances(P,U)
    gated = np.nonzero((d>=1)&(d<=k))[0]
    b = min(sum(pi2[s,a]*P[s,a,d>d[s]].sum() for a in range(3)) for s in gated)
    print(f'  k={k}: base-policy ascent floor b = {b:.4f}  (> 0, so recoverable)')
    # reset probability under M_S within l steps
    for S in (10.,1e3,1e5,1e7):
        pol = pi2.copy()
        for s in gated:
            w = np.array([1.0 if P[s,a,d<d[s]].sum()==0 else 1.0/S for a in range(3)])
            w = w*pi2[s]; pol[s] = w/w.sum()
        # l-step prob of reaching level >= k, starting from worst gated state
        Tm = np.einsum('sa,san->sn', pol, P)
        top = (d>=k)
        worst = 1.0
        for s in gated:
            v = np.zeros(P.shape[0]); v[s]=1.0; hit=0.0
            for _ in range(12):
                v = v@Tm; hit = max(hit, v[top].sum())
            worst = min(worst, hit)
        print(f'      S={S:>8.0e}  reset prob within 12 steps = {worst:.4f}')
print('  => b>0 but the reset probability collapses with S: (A3) fails.')
print('     The paper claims b>0 ==> (A3) with beta=b^(k+1). Refuted by its own family.')
