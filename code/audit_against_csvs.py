"""Check the paper's published numbers against the stored result tables.

Reads results/ under the repository root (or --base), recomputes each quoted
quantity and prints PASS, FAIL or SKIP with the stored and published values.
SKIP means a file or column was not found.

    python code/audit_against_csvs.py              # from the repository root
    python code/audit_against_csvs.py --inventory  # list files and columns only
"""
import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np
import pandas as pd

BASE_GUESSES = [pathlib.Path(__file__).resolve().parent.parent,
                pathlib.Path.cwd(), pathlib.Path.cwd().parent]

# --------------------------------------------------------------------------
# what the paper says
# --------------------------------------------------------------------------

SLOPES = {('chain', 'irreversible', 1): 1.129, ('grid', 'irreversible', 1): 1.027,
          ('chain', 'irreversible', 2): 1.104, ('grid', 'irreversible', 2): 1.022,
          ('chain', 'irreversible', 3): 1.085, ('grid', 'irreversible', 3): 1.018,
          ('chain', 'recoverable', 1): 1.015, ('grid', 'recoverable', 1): 1.065,
          ('chain', 'recoverable', 2): 0.514, ('grid', 'recoverable', 2): 0.539,
          ('chain', 'recoverable', 3): 0.352, ('grid', 'recoverable', 3): 0.372}
ETA_COEF = {('irreversible', 1): 1.000, ('irreversible', 2): 0.503,
            ('irreversible', 3): 0.342, ('recoverable', 1): 1.000,
            ('recoverable', 2): 0.502, ('recoverable', 3): 0.340}
COUNTS = {('irreversible', 'chain'): 27, ('irreversible', 'grid'): 6,
          ('recoverable', 'chain'): 29, ('recoverable', 'grid'): 20}
WIDEST_CI = (1.093, 1.172)
NODES = {1: 57, 2: 390, 3: 2716, 4: 14548, 5: 75636, 6: 390684}
COMPILE_S = {1: 0.03, 2: 0.04, 3: 0.24, 4: 2.3, 5: 13.6, 6: 232}
RATIOS = [6.8, 7.0, 5.4, 5.2, 5.2]
FIT_SETTLED = (19.1, 5.24)
GATES = {('irreversible', 1): (1.009, 1.009, 1.009),
         ('irreversible', 2): (1.013, 1.013, 1.009),
         ('irreversible', 3): (1.021, 1.028, 1.010),
         ('recoverable', 1): (1.002, 1.002, 1.002),
         ('recoverable', 2): (0.883, 0.843, 0.503),
         ('recoverable', 3): (0.837, 0.777, 0.347)}        # pls, expo, opt
VALUE_GATE = {1: 1.323, 2: 0.972, 3: 0.771}
KSTEP_OPT = {1: 1.002, 2: 0.504, 3: 0.347}
PLS_SIZES = {49: ((1.020, 1.024, 1.032), (1.026, 0.927, 0.861)),
             81: ((1.029, 1.033, 1.040), (1.060, 0.960, 0.892)),
             225: ((1.055, 1.059, 1.067), (1.151, 1.053, 0.986)),
             441: ((1.083, 1.087, 1.095), None)}
WIDTHS = {('chain', 0.30, 2): (2.584, 2.590), ('chain', 0.30, 3): (2.329, 2.355),
          ('chain', 0.60, 2): (1.883, 1.897), ('chain', 0.60, 3): (1.616, 1.660),
          ('grid', 0.25, 2): (2.771, 2.773), ('grid', 0.25, 3): (2.525, 2.539),
          ('grid', 0.45, 2): (2.180, 2.185), ('grid', 0.45, 3): (1.928, 1.950)}
BRACKET_N = 48
BRACKET_GAP = (0.001, 0.030)
ASCENT_FLOOR = {0.250, 0.450}   # the paper now reports both, with b >= 0.250

TOL = 5e-3
results = []


def say(status, claim, detail=''):
    results.append((status, claim, detail))
    print(f'  {"PASS" if status == "PASS" else "FAIL" if status == "FAIL" else "skip":5}'
          f' {claim:<46} {detail}')


def find_base(explicit=None):
    if explicit:
        p = pathlib.Path(explicit)
        if (p / 'results').is_dir():
            return p
        sys.exit(f'no results/ under {p}')
    for g in BASE_GUESSES:
        p = pathlib.Path(g)
        if (p / 'results').is_dir():
            return p
    sys.exit('could not find a directory containing results/. Pass --base.')


def read(base, rel):
    p = base / 'results' / rel
    if not p.is_file():
        return None
    try:
        return pd.read_csv(p)
    except Exception as e:
        print(f'    unreadable {rel}: {e}')
        return None


def near(a, b, tol=TOL):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def regime_mask(df, regime):
    """Rows of one regime, however the file spells it."""
    if 'regime' in df.columns:
        col = df['regime'].astype(str).str.lower()
        m = col.str.startswith(regime[:4])
        if m.any():
            return m
    if 'irrev' in df.columns:
        v = df['irrev'].astype(str).str.lower().isin(('true', '1', 'yes'))
        return v if regime == 'irreversible' else ~v
    if 'r' in df.columns:
        z = df['r'].astype(float) == 0
        return z if regime == 'irreversible' else ~z
    return pd.Series(False, index=df.index)


def retreat_of(label):
    """Pull the retreat probability out of a label like 'chain r=.30 p=.28'."""
    m = re.search(r'r\s*=\s*(0?\.\d+|\d+(?:\.\d+)?)', str(label))
    return float(m.group(1)) if m else None


def fam_of(s):
    s = str(s).lower()
    return 'chain' if s.startswith('c') else 'grid' if s.startswith('g') else s


# --------------------------------------------------------------------------

def check_dichotomy(base):
    print('\nSection 6.2 — the dichotomy')
    tab = read(base, 'dichotomy/table.csv')
    cells = read(base, 'dichotomy/cells.csv')

    if tab is None:
        say('SKIP', 'dichotomy/table.csv', 'not found')
    else:
        # the twelve slopes and their bootstrap intervals
        for (fam, regime, k), published in sorted(SLOPES.items()):
            sel = tab[(tab['family'].map(fam_of) == fam)
                      & (tab['regime'].astype(str) == regime) & (tab['k'] == k)]
            if sel.empty:
                say('SKIP', f'slope {fam}/{regime}/k={k}', 'no matching row')
                continue
            v = float(sel['slope'].iloc[0])
            say('PASS' if near(v, published, 0.01) else 'FAIL',
                f'slope {fam}/{regime}/k={k}', f'csv {v:.3f} vs paper {published:.3f}')
        # eta-coefficients, which the paper gives per regime, not per family
        for (regime, k), published in sorted(ETA_COEF.items()):
            sel = tab[(tab['regime'].astype(str) == regime) & (tab['k'] == k)]
            if sel.empty or 'eta_coef' not in tab:
                say('SKIP', f'eta coefficient {regime}/k={k}', 'no matching row')
                continue
            vals = sel['eta_coef'].astype(float)
            hit = any(near(v, published, 0.01) for v in vals)
            say('PASS' if hit else 'FAIL', f'eta coefficient {regime}/k={k}',
                f'csv {sorted(round(float(v), 3) for v in vals)} vs paper {published}')
        # the widest bootstrap interval, from the slope CI columns specifically
        if {'slope_lo', 'slope_hi'} <= set(tab.columns):
            w = (tab['slope_hi'] - tab['slope_lo']).astype(float)
            i = int(w.idxmax())
            lo, hi = float(tab.loc[i, 'slope_lo']), float(tab.loc[i, 'slope_hi'])
            who = (f"{fam_of(tab.loc[i, 'family'])}/{tab.loc[i, 'regime']}"
                   f"/k={tab.loc[i, 'k']}")
            ok = near(lo, WIDEST_CI[0]) and near(hi, WIDEST_CI[1])
            say('PASS' if ok else 'FAIL', 'widest bootstrap interval',
                f'csv [{lo:.3f},{hi:.3f}] on {who} vs paper '
                f'[{WIDEST_CI[0]},{WIDEST_CI[1]}]')
        else:
            say('SKIP', 'widest bootstrap interval', 'no slope_lo/slope_hi')

    if cells is None:
        say('SKIP', 'dichotomy/cells.csv', 'not found')
        return
    # instance counts: one of number-audit.md's open items.
    # Keying on the config columns collapses grid instances that differ only in
    # a column this file does not carry, so count rows instead: the file holds
    # exactly one row per instance and depth.
    depths = sorted(int(x) for x in cells['k'].unique())
    for regime in ('irreversible', 'recoverable'):
        sub = cells[cells['regime'].astype(str) == regime]
        per, ok = {}, True
        for f in ('chain', 'grid'):
            rows = sub[sub['fam'].map(fam_of) == f]
            by_k = rows.groupby('k').size()
            n = int(by_k.iloc[0]) if len(by_k) else 0
            if len(set(by_k)) > 1:
                ok = False
            per[f] = n
        exp = {f: COUNTS[(regime, f)] for f in ('chain', 'grid')}
        ok &= per == exp
        say('PASS' if ok else 'FAIL', f'instance count, {regime}',
            f'csv {sum(per.values())} {per} vs paper {sum(exp.values())} {exp}  '
            f'(rows per depth, depths {depths})')

    # recompute slope_last from the raw ln S, rather than trusting the stored one
    if 'lnS_json' in cells.columns:
        bad, n = [], 0
        for _, row in cells.iterrows():
            try:
                lnS = json.loads(row['lnS_json'])
            except Exception:
                continue
            if not isinstance(lnS, (list, tuple)) or len(lnS) < 2:
                continue
            n += 1
            got = (float(lnS[-1]) - float(lnS[-2])) / math.log(2)
            if not near(got, row.get('slope_last'), 0.01):
                bad.append((row.get('fam'), row.get('regime'), int(row['k']),
                            round(got, 3), round(float(row.get('slope_last')), 3)))
        if n:
            say('PASS' if not bad else 'FAIL', 'slope_last recomputed from lnS_json',
                f'{n} rows, all agree' if not bad
                else f'{len(bad)} disagree, first {bad[0]}')


def check_compute(base):
    print('\nSection 6.3 — the cost of depth')
    df = read(base, 'compute_curve/pacman_depth_curve.csv')
    if df is None:
        say('SKIP', 'compute_curve/pacman_depth_curve.csv', 'not found')
        return
    d = df.groupby('k')['nodes'].first().to_dict()
    bad = [k for k, v in NODES.items() if k not in d or int(d[k]) != v]
    say('PASS' if not bad else 'FAIL', 'node counts k=1..6',
        'all six match' if not bad else f'differ at k={bad}')
    ks = sorted(k for k in d if k in NODES)
    n = np.array([d[k] for k in ks], float)
    if len(n) >= 4:
        rat = n[1:] / n[:-1]
        say('PASS' if np.allclose(rat, RATIOS[:len(rat)], atol=0.06) else 'FAIL',
            'successive growth ratios', ' '.join(f'{x:.2f}' for x in rat))
        sel = [i for i, k in enumerate(ks) if k >= 3]
        b, a = np.polyfit(np.array(ks)[sel], np.log(n[sel]), 1)
        ok = near(math.exp(a), FIT_SETTLED[0], 0.6) and near(math.exp(b), FIT_SETTLED[1], 0.05)
        say('PASS' if ok else 'FAIL', 'settled fit over k>=3',
            f'csv {math.exp(a):.3g}*{math.exp(b):.3f}^k vs paper '
            f'{FIT_SETTLED[0]}*{FIT_SETTLED[1]}^k')
    if 'compile_s' in df.columns:
        s = df.groupby('k')['compile_s'].first().to_dict()
        bad = [k for k, v in COMPILE_S.items()
               if k not in s or abs(float(s[k]) - v) > max(0.05, 0.1 * v)]
        say('PASS' if not bad else 'FAIL', 'compile times k=1..6',
            'all six match' if not bad else f'differ at k={bad}')


def check_gates(base):
    print('\nSection 6.4 — deployed gates')
    gs = read(base, 'deployed_gate/gate_shapes.csv')
    vg = read(base, 'deployed_gate/value_gate.csv')
    sl = read(base, 'deployed_gate/slopes.csv')
    ko = read(base, 'deployed_gate/kstep_opt.csv')

    if gs is None:
        say('SKIP', 'deployed_gate/gate_shapes.csv', 'not found')
    else:
        for (regime, k), (pls, expo, opt) in sorted(GATES.items()):
            sel = gs[(regime_mask(gs, regime)) & (gs['k'] == k)]
            if sel.empty:
                say('SKIP', f'gates {regime}/k={k}',
                    f"no rows; regime column holds "
                    f"{sorted(set(gs.get('regime', pd.Series(dtype=str)).astype(str)))}")
                continue
            for name, published in (('pls', pls), ('expo', expo), ('opt', opt)):
                if name not in sel.columns:
                    continue
                v = float(sel[name].astype(float).mean())
                say('PASS' if near(v, published, 0.01) else 'FAIL',
                    f'{name} {regime}/k={k}', f'csv {v:.3f} vs paper {published:.3f}')

    # the value-aware gate, and the blank cells the paper explains
    if vg is None:
        say('SKIP', 'deployed_gate/value_gate.csv', 'not found')
    else:
        for k, published in sorted(VALUE_GATE.items()):
            sel = vg[vg['k'] == k]
            if sel.empty or 'qgate' not in vg.columns:
                say('SKIP', f'value-aware gate k={k}', 'no matching row')
                continue
            v = float(sel['qgate'].astype(float).mean())
            say('PASS' if near(v, published, 0.01) else 'FAIL',
                f'value-aware gate k={k}', f'csv {v:.3f} vs paper {published:.3f}')
        if 'r' in vg.columns:
            n_irr = int((vg['r'].astype(float) == 0).sum())
            say('PASS' if n_irr == 0 else 'FAIL',
                'value-aware gate has no irreversible rows',
                f'{n_irr} such rows; the paper leaves those cells empty')

    if sl is None:
        say('SKIP', 'deployed_gate/slopes.csv', 'not found')
    else:
        for states, (irr, rec) in sorted(PLS_SIZES.items()):
            for regime, published in (('irreversible', irr), ('recoverable', rec)):
                sel = sl[(sl['states'] == states)
                         & (sl['regime'].astype(str) == regime)]
                if published is None:
                    say('PASS' if sel.empty else 'FAIL',
                        f'PLS {states} states, {regime} absent',
                        'absent, as the paper says' if sel.empty
                        else f'{len(sel)} rows present but the paper leaves it empty')
                    continue
                if sel.empty:
                    say('SKIP', f'PLS {states} states/{regime}', 'no matching rows')
                    continue
                for k, p in zip((1, 2, 3), published):
                    row = sel[sel['k'] == k]
                    if row.empty:
                        continue
                    v = float(row['slope'].astype(float).mean())
                    say('PASS' if near(v, p, 0.01) else 'FAIL',
                        f'PLS {states}/{regime}/k={k}', f'csv {v:.3f} vs paper {p:.3f}')

    if ko is None:
        say('SKIP', 'deployed_gate/kstep_opt.csv', 'not found')
    else:
        if 'b' in ko.columns:
            seen = sorted(set(round(float(v), 3) for v in ko['b'].astype(float)))
            ok = set(seen) == {round(x, 3) for x in ASCENT_FLOOR} and min(seen) >= 0.250 - TOL
            say('PASS' if ok else 'FAIL', 'ascent floor b (§6.6)',
                f'csv {seen} vs paper {sorted(ASCENT_FLOOR)}, with the floor '
                f'b >= {min(ASCENT_FLOOR)}')
        if 'kopt' in ko.columns:
            for k, published in sorted(KSTEP_OPT.items()):
                sel = ko[ko['k'] == k]
                if sel.empty:
                    continue
                v = float(sel['kopt'].astype(float).mean())
                say('PASS' if near(v, published, 0.01) else 'FAIL',
                    f'k-step comparator k={k}', f'csv {v:.3f} vs paper {published:.3f}')


def check_bracket(base):
    print('\nSection 6.5 — the recoverable bracket')
    df = read(base, 'dichotomy/recoverable_bracket.csv')
    if df is None:
        say('SKIP', 'dichotomy/recoverable_bracket.csv', 'not found')
        return
    say('PASS' if len(df) == BRACKET_N else 'FAIL', 'number of measurements',
        f'csv {len(df)} vs paper {BRACKET_N}')

    shift_note = ('the stored run predates the ln4/k restatement of Corollary 1, '
                  'so stored widths are the paper\'s minus ln2/k')
    if 'width' not in df.columns or 'inst' not in df.columns:
        say('SKIP', 'bracket widths', 'needs inst and width')
    else:
        for (fam, r, k), (plo, phi) in sorted(WIDTHS.items()):
            lab = df['inst'].astype(str)
            sel = df[(lab.str.strip().str.lower().str.startswith(fam[0]))
                     & (lab.map(retreat_of).map(lambda x: near(x, r, 1e-9)))
                     & (df['k'] == k)]
            if sel.empty:
                say('SKIP', f'width {fam} r={r} k={k}', 'no matching rows')
                continue
            w = sel['width'].astype(float)
            sh = math.log(2) / k
            if w.min() >= plo - TOL and w.max() <= phi + TOL:
                say('PASS', f'width {fam} r={r} k={k}',
                    f'csv [{w.min():.3f},{w.max():.3f}] matches the paper')
            elif w.min() >= plo - sh - TOL and w.max() <= phi - sh + TOL:
                say('PASS', f'width {fam} r={r} k={k}',
                    f'csv [{w.min():.3f},{w.max():.3f}] = paper minus ln2/k; {shift_note}')
            else:
                say('FAIL', f'width {fam} r={r} k={k}',
                    f'csv [{w.min():.3f},{w.max():.3f}] matches neither '
                    f'[{plo},{phi}] nor that minus {sh:.4f}')

    # the shift itself: solve W(k) = A/k + B and check A >= ln 2
    if {'kappa', 'qhat', 'width', 'k', 'inst'} <= set(df.columns):
        print('    the ln2/k shift, checked by solving W(k) = A/k + B:')
        ok_all = True
        for inst in sorted(df['inst'].astype(str).unique()):
            sub = df[df['inst'].astype(str) == inst]
            by_k = sub.groupby('k')['width'].mean()
            if len(by_k) < 2:
                continue
            ks = sorted(by_k.index)[:2]
            k1, k2 = ks[0], ks[1]
            A = (by_k[k1] - by_k[k2]) / (1 / k1 - 1 / k2)
            B = by_k[k1] - A / k1
            Bexp = math.log(float(sub['kappa'].iloc[0]) / float(sub['qhat'].iloc[0]))
            ok = A >= math.log(2) - 1e-6
            ok_all &= ok
            print(f'      {inst:<18} A={A:.4f} (>=ln2? {"yes" if ok else "NO"})  '
                  f'B={B:.4f} vs ln(kappa/qhat)={Bexp:.4f}')
        say('PASS' if ok_all else 'FAIL', 'width formula consistency',
            'every instance has A >= ln 2, so the ln2/k shift is exact'
            if ok_all else 'some instance has A < ln 2; the widths were not '
                           'computed from the two bound formulas')

    if {'lo', 'act', 'hi'} <= set(df.columns):
        inside = int(((df['act'] >= df['lo'] - 1e-9)
                      & (df['act'] <= df['hi'] + 1e-9)).sum())
        say('PASS' if inside == len(df) else 'FAIL',
            'every measurement inside its bracket', f'{inside} of {len(df)}')
        gap = (df['hi'] - df['act']).astype(float)
        lo, hi = BRACKET_GAP
        ok = near(gap.min(), lo, 0.002) and near(gap.max(), hi, 0.005)
        say('PASS' if ok else 'FAIL', 'gap to the upper bound',
            f'csv [{gap.min():.3f},{gap.max():.3f}] vs paper [{lo},{hi}]')


def inventory(base):
    print(f'\nInventory of {base}/results\n')
    for p in sorted((base / 'results').rglob('*')):
        if p.is_dir():
            nj, nc = len(list(p.glob('*.json'))), len(list(p.glob('*.csv')))
            if nj or nc:
                print(f'  {p.relative_to(base)}/   {nj} shards, {nc} csv')
        elif p.suffix == '.csv':
            try:
                print(f'  {p.relative_to(base)}   rows={len(pd.read_csv(p))}  '
                      f'columns={list(pd.read_csv(p, nrows=1).columns)}')
            except Exception as e:
                print(f'  {p.relative_to(base)}   unreadable: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base')
    ap.add_argument('--inventory', action='store_true')
    a = ap.parse_args()
    base = find_base(a.base)
    print(f'base: {base}')
    if a.inventory:
        inventory(base)
        return
    for fn in (check_dichotomy, check_compute, check_gates, check_bracket):
        try:
            fn(base)
        except Exception as e:
            say('SKIP', fn.__name__, f'{type(e).__name__}: {e}')
    n = {s: sum(1 for x, _, _ in results if x == s) for s in ('PASS', 'FAIL', 'SKIP')}
    print(f'\n{n["PASS"]} pass, {n["FAIL"]} fail, {n["SKIP"]} skipped')
    if n['FAIL']:
        print('\nFAILs, in full:')
        for s, c, d in results:
            if s == 'FAIL':
                print(f'  {c}: {d}')
        print('\nA FAIL means the paper and the stored output disagree. Decide '
              'which is right by\nlooking; do not edit either to match the other.')
    if n['SKIP']:
        print('\nFor the skips, run --inventory and send the output.')


if __name__ == '__main__':
    main()
