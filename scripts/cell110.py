# notebook cell 110
def viol_fixed(P, U, pol, T, mu):
    Ul = sorted(U); pU = (pol*P[:,:,Ul].sum(-1)).sum(1)
    Tm = np.einsum('sa,sat->st', pol, P)
    v = mu.copy(); hit = 0.0
    for _ in range(T):
        hit += float(v @ pU); v = v @ Tm; v[Ul] = 0.0
    return hit

def _pol(logit, pi):
    z = logit + np.log(np.maximum(pi,1e-300)); z -= z.max(1,keepdims=True)
    w = np.exp(z); return w/w.sum(1,keepdims=True)

def logits_for(P,U,pi,k,gate,beta):
    nS = P.shape[0]; d = E.distances(P,U,nS,2)
    gated = (d<=k); gated[sorted(U)] = False
    hz = kstep_hazard(P,U,pi,k)
    if gate=='pls':  L = beta*np.log(np.clip(1.0-hz,1e-12,1.0))
    elif gate=='exp': L = -beta*hz
    else:
        best = np.zeros_like(hz,bool); best[np.arange(nS),np.argmin(hz,1)] = True
        L = np.where(best, 0.0, -np.log(beta))
    L[~gated] = 0.0
    return L, gated

def budget_at_target(P,U,pi,k,gate,T,eta,mu,bmax=1e6,iters=60):
    """tune beta until the target eta is just met, then report how the
       strictness budget is distributed across gated states"""
    f = lambda b: viol_fixed(P,U,_pol(logits_for(P,U,pi,k,gate,b)[0],pi),T,mu)
    if f(bmax) > eta: return None
    lo, hi = (1.0, bmax) if gate=='bb' else (0.0, bmax)
    for _ in range(iters):
        mid = np.sqrt(lo*hi) if gate=='bb' else (lo+hi)/2
        if f(mid) > eta: lo = mid
        else: hi = mid
    L, gated = logits_for(P,U,pi,k,gate,hi)
    z = L[gated]; rho = np.exp(z.max(1)-z.min(1)); S = float(rho.max())
    return dict(S=S, lnS=float(np.log(S)), med=float(np.median(rho)/S),
                frac_half=float((rho<S/2).mean()), frac_tenth=float((rho<S/10).mean()),
                frac_full=float((rho > 0.9*S).mean()), n=len(rho))

print(f"{'inst':>12}{'k':>3}{'gate':>6}{'ln S':>8}{'med rho/S':>11}"
      f"{'at ~S':>8}{'<S/10':>8}")
rows=[]
for nm,(n,r,p) in {'grid r=.25':(7,0.25,0.30), 'grid r=.45':(7,0.45,0.40)}.items():
    P,U,pi = grid_r(n,r,p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    for k in (2,3):
        for gate in ('pls','exp','bb'):
            o = budget_at_target(P,U,pi,k,gate,2000,1e-3,mu)
            if o is None: print(f"{nm:>12}{k:>3}{gate:>6}   target unreachable"); continue
            rows.append(dict(inst=nm,k=k,gate=gate,**o))
            print(f"{nm:>12}{k:>3}{gate:>6}{o['lnS']:>8.2f}{o['med']:>11.3f}"
                  f"{o['frac_full']:>8.2f}{o['frac_tenth']:>8.2f}")
B = pd.DataFrame(rows)
B.to_csv(f'{BASE}/results/deployed_gate/budget_profile.csv', index=False)
print("\nall three now hit the same eta at T=2000, so ln S is comparable.")
print("'at ~S' is the fraction of gated states spending the full budget.")
