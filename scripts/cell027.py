# notebook cell 27
H, W = 6, 4
# sweep (r, p_adv) directly; keep only cells where alpha and eta0 are both usable
grid=[]
for r in [0.0, 0.15, 0.3, 0.45, 0.6, 0.75]:
    for p in [0.10, 0.18, 0.28, 0.40]:
        P,U,pi = wide_chain(H,W,r,p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
        Ts=[200,320,480,700]
        ms=[m_of(P,U,pi,nS,2,T) for T in Ts]
        if min(ms) < 1e-6: continue
        a=np.polyfit(np.log(Ts), np.log(ms),1)[0]
        e0=[E.violation_prob(P,U,pi,nS,2,T,2,1.0,mu) for T in [200,700]]
        grid.append(dict(r=r,p=p,alpha=a,e0_200=e0[0],e0_700=e0[1]))
G=pd.DataFrame(grid)
print(G.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

usable = G[(G.e0_200>0.02) & (G.e0_700<0.995)]
print(f"\nusable cells: {len(usable)},  alpha range "
      f"{usable.alpha.min():.3f} to {usable.alpha.max():.3f}")
