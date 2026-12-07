# notebook cell 75
def policy_fast(P, U, pi, T, k, S):
    nS, nA, _ = P.shape; Ul = sorted(U)
    d = E.distances(P, U, nS, nA); gated = (d <= k); gated[Ul] = False
    pU = P[:, :, Ul].sum(-1); V = np.zeros(nS); pol = np.empty((T, nS, nA))
    for t in range(T-1, -1, -1):
        Q = pU + P @ V
        order = np.argsort(Q, 1)
        Qs = np.take_along_axis(Q, order, 1); ps = np.take_along_axis(pi, order, 1)
        best = np.full(nS, np.inf); bj = np.ones(nS, int)
        for j in range(1, nA+1):
            w = np.full((nS, nA), 1.0/S); w[:, :j] = 1.0
            val = (w*ps*Qs).sum(1)/(w*ps).sum(1)
            bj = np.where(val < best, j, bj); best = np.minimum(best, val)
        ws = np.where(np.arange(nA)[None, :] < bj[:, None], 1.0, 1.0/S)
        w = np.empty_like(ws); np.put_along_axis(w, order, ws, 1)
        q = w*pi; q /= q.sum(1, keepdims=True); q[~gated] = pi[~gated]
        pol[t] = q
        Vn = (pi*Q).sum(1); Vn[gated] = best[gated]; Vn[Ul] = 0.0; V = Vn
    return pol

def m_pol(P, U, pol, k, T):
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P, U, nS, 2); g = (d <= k); g[Ul] = False; ng = ~g
    v = np.zeros(nS); v[0] = 1.0; m = 0.0
    for t in range(T):
        Tm = np.einsum('sa,sat->st', pol[t], P)
        m += float(v[ng] @ Tm[ng][:, g].sum(1)); v = v @ Tm; v[Ul] = 0.0
    return m

# sanity: m_pol with the base policy equals m_fast
P,U,pi = grid_r(7,0.3,0.3)
base = np.repeat(pi[None], 300, 0)
print('m_pol == m_fast:', abs(m_pol(P,U,base,2,300) - m_fast(P,U,pi,2,300)) < 1e-10)

rows = []
for _, x in Gok.iterrows():
    P, U, pi = grid_r(int(x.n), x.r, x.p); nS = P.shape[0]
    mu = np.zeros(nS); mu[0] = 1.0
    Hd = int(E.distances(P, U, nS, 2)[0])
    # the fit's own window: horizons where eta0 is informative at k=2
    Tw = [T for T in (120,200,320,480,700)
          if T >= 4*(Hd-2)/0.5 and 0.01 < vprob(P,U,pi,T,2,1.0,mu) < 0.995]
    if len(Tw) < 3: continue
    m0 = [m_fast(P, U, pi, 2, T) for T in Tw]
    mk = [m_pol(P, U, policy_fast(P, U, pi, T, 2, 50.0), 2, T) for T in Tw]
    if min(m0) < 1e-9 or min(mk) < 1e-9: continue
    a0 = np.polyfit(np.log(Tw), np.log(m0), 1)[0]
    ak = np.polyfit(np.log(Tw), np.log(mk), 1)[0]
    rows.append(dict(n=x.n, r=x.r, p=x.p, Tw=len(Tw), a0_win=a0, ak_win=ak,
                     gap=ak-a0, coef=x.coef, se=x.se, a0_old=x.alpha0))
W = pd.DataFrame(rows)
print(f'{len(W)} cells with a >=3-point window\n')
print(W[['n','r','p','a0_old','a0_win','ak_win','gap','coef']]
      .sort_values('gap').to_string(index=False, float_format=lambda v: f'{v:.3f}'))

A, C = W.gap.values, W.coef.values
w8 = 1/W.se.values**2
sl, ic = np.polyfit(A, C, 1, w=np.sqrt(w8))
pr = sl*A + ic
print(f'\ncoef vs (alpha_k - alpha_0), same window, weighted:')
print(f'   slope {sl:.3f}   intercept {ic:+.3f}   '
      f'R2 {1-((C-pr)**2).sum()/((C-C.mean())**2).sum():.3f}')
print('   theory: slope 1, intercept 0     chain family: 1.109, -0.011')
print(f'\nalpha_k in the window: mean {W.ak_win.mean():.3f}  sd {W.ak_win.std():.3f}')
