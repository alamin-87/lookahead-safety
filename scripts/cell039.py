# notebook cell 39
def cycle_stats(H, W, r, p, k=2, S=50.0, Ts=(200,320,480,700)):
    P,U,pi = wide_chain(H,W,r,p); nS=P.shape[0]
    gated,blind,d = gated_sets(P,U,nS,2,k)
    g=set(gated)
    out=[]
    for T in Ts:
        pol = optimal_policy(P,U,pi,nS,2,T,k,S)
        v=np.zeros(nS); v[0]=1.0
        m=0.0; gated_time=0.0; alive=0.0
        for t in range(T):
            Tm=np.einsum('sa,sat->st',pol[t],P)
            m += sum(v[s]*Tm[s,t2] for s in range(nS) if s not in g for t2 in g)
            gated_time += sum(v[s] for s in g)
            alive += v.sum()
            v=v@Tm
            for u in U: v[u]=0.0
        out.append((T, m, gated_time/max(m,1e-12), alive/max(m,1e-12)))
    return out

print(f"{'r':>6}{'p':>6}{'T':>6}{'m^k':>9}{'gated/cycle':>13}{'cycle len':>11}")
for _,x in Q.head(5).iterrows():
    for T,m,gpc,cyc in cycle_stats(int(x.H),4,x.r,x.p):
        print(f"{x.r:>6.2f}{x.p:>6.2f}{T:>6}{m:>9.3f}{gpc:>13.3f}{cyc:>11.3f}")
    print()
print("bound: gated sojourn <= S/eps, T-free.  If 'cycle len' is flat in T,")
print("then m^k = Theta(T) exactly, i.e. alpha_k = 1 by proof rather than by fit.")
