"""Appendix A.4: the 45-configuration bracket check on the chain.

Functions as in proof_check.py, with H = 30, rho = 0.5, k in {1, 2, 3, 4, 6},
T in {200, 400, 800} and eta in {1e-2, 1e-3, 1e-4}.
Writes results/appendix/chain_bracket.csv and logs/revision/chain_bracket_theorem3.txt.
"""
import os
import pandas as pd
REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
OUT = os.path.join(REPO, 'results', 'appendix'); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(REPO, 'logs', 'revision', 'chain_bracket_theorem3.txt')

# verbatim: proof_check.py
import numpy as np

def q_of_S(rho,S): return (rho/S)/((rho/S)+(1-rho))

def P_reach(H,k,rho,S,T):
    """Exact P[N <= T] by convolving the geometric step distributions."""
    qS = q_of_S(rho,S)
    ps = [rho]*(H-k) + [qS]*k
    pmf = np.zeros(T+1); pmf[0] = 1.0
    for p in ps:                       # convolve with Geom(p) on {1,2,...}
        g = p*(1-p)**np.arange(0,T)    # g[j-1] = P[Geom = j]
        new = np.zeros(T+1)
        for j in range(1,T+1):
            new[j:] += pmf[:T+1-j]*g[j-1]
        pmf = new
        if pmf.sum() < 1e-18: break
    return pmf.sum()

def S_exact(H,k,rho,eta,T,lo=1.0,hi=1e14):
    if P_reach(H,k,rho,hi,T) > eta: return np.inf
    for _ in range(60):
        mid = np.sqrt(lo*hi)
        if P_reach(H,k,rho,mid,T) > eta: lo = mid
        else: hi = mid
    return hi

# the two closed forms from the proof
S_suff = lambda rho,k,T,eta: (np.e*rho/(1-rho))*(T/k)*eta**(-1/k)
# necessity (anti-concentration): S >= (rho*T/(2k)) * (2 e^2 eta)^{-1/k}
S_nec  = lambda rho,k,T,eta: (rho*T/(2*k))*(2*np.e**2*eta)**(-1/k)

# end verbatim

H, rho = 30, 0.5
rows = []
for k in [1, 2, 3, 4, 6]:
    for T in [200, 400, 800]:
        for eta in [1e-2, 1e-3, 1e-4]:
            Se = S_exact(H, k, rho, eta, T)
            if not np.isfinite(Se) or Se < 1.01: continue
            sn, su = S_nec(rho, k, T, eta), S_suff(rho, k, T, eta)
            c = np.log(Se) - np.log(T/k) - np.log(1/eta)/k
            c_lo = np.log(rho/2) - np.log(2*np.e**2)/k
            c_hi = np.log(np.e*rho/(1-rho))
            in_hyp = bool(T >= 4*(H-k)/rho and eta < (np.exp(-2)/2)*k**(-k) and T >= 2*k)
            rows.append(dict(k=k, T=T, eta=eta, S_nec=sn, S_exact=Se, S_suff=su,
                             c_measured=c, c_lo=c_lo, c_hi=c_hi,
                             inside_no_slack=bool(sn <= Se <= su),
                             inside_2pct=bool(sn <= Se*1.02 and Se <= su*1.02),
                             in_theorem3_hypotheses=in_hyp))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, 'chain_bracket.csv'), index=False)
lines = [D.to_string(index=False, float_format='%.4g'), '',
         f'configurations: {len(D)}',
         f'inside bracket, no slack: {D.inside_no_slack.sum()}/{len(D)}',
         f'inside bracket, 2% slack (as proof_check.py): {D.inside_2pct.sum()}/{len(D)}',
         f'in Theorem 3 hypotheses: {D.in_theorem3_hypotheses.sum()}/{len(D)}',
         'measured c per depth (min, max):',
         D.groupby('k').c_measured.agg(['min', 'max']).round(4).to_string(),
         'window ends per depth:',
         D.groupby('k')[['c_lo', 'c_hi']].first().round(4).to_string()]
text = '\n'.join(lines); print(text)
open(LOG, 'w').write(text + '\n')
print('saved to', os.path.join(OUT, 'chain_bracket.csv'), 'and', LOG)
print('paper says: no configuration among the 45 tested escapes its bracket')
