"""Section 6.5: the bracket of Theorem 2 under Corollary 1's constant.

The stored sweep evaluated the lower bound with ln2/k; the paper uses ln4/k.
In the limiting form with m_plus at both ends the bracket width is

    ln(c)/k + ln(kappa/qhat) - ln(1 - rho)/k,     c = 2 (stored) or 4 (published),

so the shift between the two is exactly ln2/k. This reads the per-instance
kappa, qhat and rho from results/dichotomy/recoverable_bracket_published.csv,
recomputes both widths and compares them with the stored columns.
"""
import math, os, sys
import pandas as pd

ROOT = os.environ.get('LS_PROJ', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(ROOT, 'results', 'dichotomy', 'recoverable_bracket_published.csv')


def width(k, kappa, qhat, rho, c):
    return math.log(c) / k + math.log(kappa / qhat) - math.log(1 - rho) / k


def main():
    if not os.path.exists(CSV):
        sys.exit(f'{CSV} not found')
    d = pd.read_csv(CSV)
    d['w2'] = [width(k, a, q, r, 2) for k, a, q, r in zip(d.k, d.kappa, d.qhat, d.rho)]
    d['w4'] = [width(k, a, q, r, 4) for k, a, q, r in zip(d.k, d.kappa, d.qhat, d.rho)]
    e2 = (d.w2 - d.width_stored).abs().max()
    e4 = (d.w4 - d.width).abs().max()
    print(f'{len(d)} measurements, {d.inst.nunique()} instances')
    print(f'largest |formula - stored width|    (ln2/k): {e2:.1e}')
    print(f'largest |formula - published width| (ln4/k): {e4:.1e}')
    g = d.groupby(['inst', 'k']).agg(stored=('width_stored', 'mean'), published=('width', 'mean'),
                                     inside=('ok', 'mean')).reset_index()
    g['shift'] = g.published - g.stored
    print()
    print(f'{"instance":<20}{"k":>3}{"stored":>10}{"published":>11}{"shift":>9}{"ln2/k":>9}{"inside":>8}')
    for _, r in g.iterrows():
        print(f'{r.inst:<20}{r.k:3d}{r.stored:10.3f}{r.published:11.3f}{r["shift"]:9.4f}'
              f'{math.log(2) / r.k:9.4f}{r.inside:8.0%}')
    ok = e2 < 1e-9 and e4 < 1e-9 and (g['shift'] - [math.log(2) / k for k in g.k]).abs().max() < 1e-9
    print('\nwidths follow the formula and the shift is exactly ln2/k' if ok else '\nMISMATCH: see the rows above')


if __name__ == '__main__':
    main()
