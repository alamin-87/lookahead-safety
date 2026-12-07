# notebook cell 180
# why batch.py's self-test reports 2.49, and what the agreement is
import sys, glob, os, numpy as np
ROOT='.'
REPO=f'{ROOT}/lookahead-safety-repo'
for d in (f'{REPO}/code',):
    if d not in sys.path: sys.path.insert(0, d)
import e1_chain as E, batch, sparse

LO, HI = 4.0, 22.0
print('='*92)
print("1. batch.py's own self-test setting, cell by cell")
print('='*92)
print(f"{'H':>3}{'r':>6}{'k':>3}{'T':>6}{'interp S':>14}{'bisect S':>14}"
      f"{'ln S bisect':>13}{'in [4,32]?':>12}{'rel diff':>11}")
worst_all=worst_in=0.0
for H in (8,10):
    for r in (0.0,0.25):
        for k in (1,2,3):
            Ts=[120,240]
            got=batch.chain_required(H,r,k,Ts,1e-2)
            for T in Ts:
                ref=E.measure(H,r,k,T,1e-2)['S']
                if not np.isfinite(ref) or ref<=1:
                    print(f'{H:>3}{r:>6}{k:>3}{T:>6}{got[T]:>14.4g}{"inf/<=1":>14}'
                          f'{"-":>13}{"-":>12}{"-":>11}'); continue
                lnref=float(np.log(ref)); inspan = 4.0<=lnref<=32.0
                rel=abs(got[T]-ref)/ref
                worst_all=max(worst_all,rel)
                if inspan: worst_in=max(worst_in,rel)
                print(f'{H:>3}{r:>6}{k:>3}{T:>6}{got[T]:>14.4g}{ref:>14.4g}'
                      f'{lnref:>13.4f}{("yes" if inspan else "NO -- BELOW"):>12}'
                      f'{rel:>11.2e}')
print(f'\nworst over every cell          : {worst_all:.3e}')
print(f'worst over the in-span cells   : {worst_in:.3e}'
      if worst_in else '\nno cell was in span at this setting')

print('\n' + '='*92)
print("2. the production path against the bisection, at eta=1e-3")
print('='*92)
print(f"{'H':>4}{'r':>6}{'k':>3}{'T':>6}{'interp lnS':>13}{'bisect lnS':>13}"
      f"{'in [4,22]?':>12}{'|d lnS|':>11}")
worst=0.0; n_in=0
for H in (10,20,30):
    for r in (0.0,0.25):
        for k in (1,2,3):
            Ts=[1000,2000]
            try: got=sparse.chain_required(H,r,k,Ts,1e-3,n_grid=250,
                                           lnS_lo=LO,lnS_hi=HI)
            except Exception as e:
                print(f'{H:>4}{r:>6}{k:>3}{"":>6} sparse failed: '
                      f'{type(e).__name__}: {str(e)[:50]}'); continue
            for T in Ts:
                ref=E.measure(H,r,k,T,1e-3)['S']
                if not np.isfinite(ref) or ref<=1:
                    print(f'{H:>4}{r:>6}{k:>3}{T:>6}{np.log(got[T]):>13.4f}'
                          f'{"inf/<=1":>13}{"-":>12}{"-":>11}'); continue
                a,b=float(np.log(got[T])),float(np.log(ref))
                inspan = LO<=b<=HI and LO<=a<=HI
                d=abs(a-b)
                if inspan: worst=max(worst,d); n_in+=1
                print(f'{H:>4}{r:>6}{k:>3}{T:>6}{a:>13.4f}{b:>13.4f}'
                      f'{("yes" if inspan else "NO"):>12}{d:>11.3e}')
print(f'\n{n_in} cells with both in span; worst |d ln S| = {worst:.3e}')
print(f'the paper says the two agree to 2.5e-05 in ln S where both run -> '
      f'{"consistent" if worst <= 5e-5 else "NOT consistent, the line needs rechecking"}')
