"""k-step bang-bang gate vs the full-horizon optimum, two-action grid."""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL, section6_4_three_action as T3, section6_4_grid_gate as G

P,U,pi,mu = G.coerce(G.reference_grid(7,0.25))
d = GL.distances(P,U); mdp = GL.compile_mdp(P,U)
print('reference_grid n=7 r=0.25, fixed window T=1000->2000, eta=1e-3')
print(f'{"k":>3}{"optimal":>12}{"k-step bb":>12}{"difference":>13}')
for k in (1,2,3):
    o = [np.log(GL.required_S(P,U,pi,d,k,mu,T,1e-3,'optimal',mdp=mdp)) for T in (1000,2000)]
    b = [np.log(T3.required_S_bb(P,U,pi,d,k,mu,T,1e-3,mdp=mdp)) for T in (1000,2000)]
    so = (o[1]-o[0])/np.log(2); sb = (b[1]-b[0])/np.log(2)
    print(f'{k:3d}{so:12.4f}{sb:12.4f}{sb-so:13.4f}')
