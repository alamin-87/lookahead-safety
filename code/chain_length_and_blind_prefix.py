"""Which chain length H actually produces the published irreversible slopes,
and what does the blind-prefix condition T >= 4(H-k)/rho ask for there?"""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import sparse, tau as TAU
rho = 0.5
print(f'{"H":>5}{"tau(k=1)":>10}{"4(H-k)/rho":>12}   slopes k=1/2/3 over T=2000..4000')
for H in (10,30,60,90,95,100,120):
    sl=[]
    for k in (1,2,3):
        S = sparse.chain_required(H, 0.0, k, [2000,4000], 1e-3)
        sl.append((np.log(S[4000])-np.log(S[2000]))/np.log(2))
    t = TAU.tau(H,0.0,1)
    print(f'{H:5d}{t:10.1f}{4*(H-1)/rho:12.0f}   '
          + ' / '.join(f'{x:.3f}' for x in sl))
print()
print('published chain irreversible slopes: 1.129 / 1.104 / 1.085')
