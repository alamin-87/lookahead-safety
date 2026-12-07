"""Expected time for the base policy to first reach the gated region."""
import numpy as np, e1_chain as E

def tau(H, r, k, p_adv=0.6, rho=0.5):
    P, U, pi = E.build_chain(H, r, p_adv, rho)
    nS = H + 1
    d = E.distances(P, U, nS, E.N_ACTIONS)
    blind = d > k
    # Pbar[s,t] = base-policy transition; solve (I-Pbar_BB) tau = 1 on blind
    Pbar = np.einsum('sa,sat->st', pi, P)
    idx = np.nonzero(blind)[0]
    A = np.eye(len(idx)) - Pbar[np.ix_(idx, idx)]
    t = np.linalg.solve(A, np.ones(len(idx)))
    return float(t[list(idx).index(0)])

if __name__ == "__main__":
    H = 90
    print(f'chain H={H}, irreversible: expected arrival time at the gated region\n')
    print(f'{"k":>3}{"tau (exact)":>14}{"(H-k)/(rho p_adv)":>22}')
    for k in (1,2,3):
        print(f'{k:3d}{tau(H,0.0,k):14.1f}{(H-k)/(0.5*0.6):22.1f}')
    
    print('\nexcess of the measured slope against tau/T_geometric-mean:')
    meas = {1:[1.790,1.276,1.120,1.057,1.028],
            2:[1.766,1.272,1.119,1.056,1.027],
            3:[1.745,1.268,1.118,1.055,1.027]}
    Ts=[500,1000,2000,4000,8000,16000]
    for k in (1,2,3):
        t0=tau(H,0.0,k)
        print(f'  k={k}  tau={t0:.0f}')
        for i,s in enumerate(meas[k]):
            Tg=np.sqrt(Ts[i]*Ts[i+1])
            print(f'    {Ts[i]:6d}->{Ts[i+1]:<6d} excess={s-1:7.3f}   '
                  f'tau/T={t0/Tg:7.3f}   ratio={(s-1)/(t0/Tg):6.2f}')
