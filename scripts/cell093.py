# notebook cell 93
def check_descent_step(P, U, name):
    nS = P.shape[0]; d = E.distances(P, U, nS, 2); worst = 0
    for s in range(nS):
        for a in range(2):
            for t in np.nonzero(P[s, a])[0]:
                if d[s] <= nS and d[t] <= nS:
                    worst = max(worst, int(d[s] - d[t]))
    print(f'{name:>20}: largest one-step drop in distance = {worst}')
    return worst

worst = 0
for nm, (P,U,pi) in {'chain r=.30 p=.28': wide_chain(6,4,0.30,0.28),
                     'chain r=.60 p=.40': wide_chain(6,4,0.60,0.40),
                     'grid  r=.25 p=.30': grid_r(7,0.25,0.30),
                     'grid  r=.45 p=.40': grid_r(7,0.45,0.40),
                     'grid  15x15':       grid_r(15,0.25,0.30),
                     'grid  21x21':       grid_r(21,0.0,0.18)}.items():
    worst = max(worst, check_descent_step(P, U, nm))
print(f'\nmax over all instances: {worst}   (theory: 1, by the triangle inequality)')
