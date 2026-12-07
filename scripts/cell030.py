# notebook cell 30
def m_shielded(H,W,r,p,k,S,T):
    P,U,pi = wide_chain(H,W,r,p); nS=P.shape[0]
    d=E.distances(P,U,nS,2); g={s for s in range(nS) if s not in U and d[s]<=k}
    blind=d>k
    V=np.zeros(nS); pol=np.zeros((T,nS,2))
    for t in range(T-1,-1,-1):                       # optimal mechanism
        Q=np.array([[sum(P[s,a,u] for u in U)+P[s,a]@V for a in range(2)] for s in range(nS)])
        Vn=np.zeros(nS)
        for s in range(nS):
            if s in U: pol[t,s]=pi[s]; continue
            if blind[s]: pol[t,s]=pi[s]; Vn[s]=pi[s]@Q[s]
            else:
                o=np.argsort(Q[s]); best=np.inf; bw=None
                for j in (1,2):
                    w=np.full(2,1.0/S); w[o[:j]]=1.0
                    val=(w*pi[s]*Q[s]).sum()/(w*pi[s]).sum()
                    if val<best: best,bw=val,w
                q=bw*pi[s]; pol[t,s]=q/q.sum(); Vn[s]=best
        V=Vn
    v=np.zeros(nS); v[0]=1.0; m=0.0
    for t in range(T):
        Tm=np.einsum('sa,sat->st',pol[t],P)
        m+=sum(v[s]*Tm[s,t2] for s in range(nS) if s not in g for t2 in g)
        v=v@Tm
        for u in U: v[u]=0.0
    return m

print(f"{'r':>6}{'p':>6}{'S':>7}{'alpha_0':>10}{'alpha_k':>10}{'coef':>9}")
for a,r,p,ci,_,_,_,_ in res2:
    Ts=[200,320,480]
    m0=[m_of(*wide_chain(6,4,r,p)[:3], wide_chain(6,4,r,p)[0].shape[0],2,T) for T in Ts]
    mk=[m_shielded(6,4,r,p,2,50.0,T) for T in Ts]
    a0=np.polyfit(np.log(Ts),np.log(m0),1)[0]
    ak=np.polyfit(np.log(Ts),np.log(np.maximum(mk,1e-12)),1)[0]
    print(f"{r:>6.2f}{p:>6.2f}{50:>7}{a0:>10.3f}{ak:>10.3f}{ci:>9.3f}")
