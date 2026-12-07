# notebook cell 25
# is W really inert, or is the lobby unreachable after the first step?
P,U,pi = wide_chain(6, 8, 0.4, 0.3); nS=P.shape[0]
d = E.distances(P,U,nS,2)
print('nS =', nS, ' distances:', d)
print('blind (d>2):', [s for s in range(nS) if d[s]>2])
Tm=np.einsum('sa,sat->st',pi,P); v=np.zeros(nS); v[0]=1.0
for t in range(1,8):
    v=v@Tm
    for u in U: v[u]=0.0
    print(f'  t={t}  lobby mass {v[:8].sum():.4f}   per-state {np.round(v[:8],3)}')
