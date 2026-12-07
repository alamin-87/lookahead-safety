import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import lobby, section6_4_normalised_gate as gates
Ts, eta = (1000, 2000), 1e-3          # one doubling is enough for the slope
print(f'{"W":>3}{"H":>4}{"r":>6}{"k":>3}{"optimal":>10}{"normalised":>12}{"plain exp":>11}{"theory":>8}')
print('-' * 57)
for (W, H, r) in [(6, 10, 0.30), (4, 14, 0.30), (6, 10, 0.60), (10, 16, 0.45)]:
    for k in (2, 3):
        P, U, pi, d = lobby.build(W, H, k, r)
        mu = np.zeros(P.shape[0]); mu[0] = 1.0
        row = []
        for kind in ('optimal', 'normalised', 'plain'):
            lnS = [np.log(gates.required_S(P, U, pi, d, k, mu, T, eta, kind)) for T in Ts]
            row.append((lnS[-1] - lnS[-2]) / np.log(2))
        print(f'{W:3d}{H:4d}{r:6.2f}{k:3d}' + ''.join(f'{x:10.3f}  ' for x in row)
              + f'{1/k:8.3f}', flush=True)
