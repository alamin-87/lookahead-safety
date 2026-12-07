# notebook cell 118
"""Section 6.5: check the bracket of Theorem 2 under the corrected constant."""
import math

# name, k, kappa, qhat, rho -- fill these from the stored per-instance table
INSTANCES = [
    # ('chain, r=0.30', 2, kappa, qhat, rho), ('chain, r=0.30', 3, kappa, qhat, rho),
]

# what the paper prints, for comparison
PAPER_OLD = {('chain, r=0.30', 2): 2.239, ('chain, r=0.30', 3): 2.107,
             ('chain, r=0.60', 2): 1.542, ('chain, r=0.60', 3): 1.404,
             ('grid, r=0.25', 2): 2.424, ('grid, r=0.25', 3): 2.297,
             ('grid, r=0.45', 2): 1.835, ('grid, r=0.45', 3): 1.705}

def width(k, kappa, qhat, rho, const):
    """const = 2 for the previous draft, 4 for the current one."""
    return math.log(const) / k + math.log(kappa / qhat) - math.log(1 - rho) / k

def main():
    if not INSTANCES:
        print(__doc__)
        print('INSTANCES is empty.  Fill it in from the stored table and re-run.\n')
        print('Meanwhile, the shift alone:')
        for k in (2, 3):
            print(f'    k={k}:  +{math.log(2)/k:.4f}')
        return
    hdr = f'{"instance":<18}{"k":>3}{"old width":>12}{"new width":>12}{"paper old":>12}{"ok?":>6}'
    print(hdr); print('-' * len(hdr))
    for name, k, kappa, qhat, rho in INSTANCES:
        old = width(k, kappa, qhat, rho, 2)
        new = width(k, kappa, qhat, rho, 4)
        ref = PAPER_OLD.get((name, k))
        ok = '' if ref is None else ('yes' if abs(old - ref) < 5e-3 else 'NO')
        r = f'{ref:12.3f}' if ref is not None else f'{"-":>12}'
        print(f'{name:<18}{k:3d}{old:12.3f}{new:12.3f}{r}{ok:>6}')
    print('\n"NO" anywhere means the published width was not computed from these '
          'formulas,\nso Section 6.5 must be regenerated rather than shifted.')

if __name__ == '__main__':
    main()
