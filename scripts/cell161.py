# notebook cell 161
# f_dichotomy.pdf and f_bracket.pdf, done properly
import json, pathlib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path('.')
OUT  = ROOT/'paper_figures'; OUT.mkdir(parents=True, exist_ok=True)
RES  = ROOT/'results'
INK  = '#1a1a1a'

# f_dichotomy.pdf
print('='*74); print('f_dichotomy.pdf'); print('='*74)
tab = pd.read_csv(RES/'dichotomy'/'table.csv')
fam = tab[tab.family != 'both'].copy()
print(fam[['k','regime','family','n','slope','slope_lo','slope_hi','pred',
           'eta_coef','eta_pred']].sort_values(['regime','family','k']).to_string(index=False))
ks = np.array(sorted(tab.k.unique()), dtype=float)

SER = [('irreversible','chain', dict(marker='o', ls='-',  mfc=INK,     mec=INK, color=INK)),
       ('irreversible','grid',  dict(marker='s', ls='-',  mfc='white', mec=INK, color=INK)),
       ('recoverable', 'chain', dict(marker='^', ls='--', mfc=INK,     mec=INK, color=INK)),
       ('recoverable', 'grid',  dict(marker='D', ls='--', mfc='white', mec=INK, color=INK))]

# panel (c): the raw lnS curves live in cells.csv's lnS_json column
cells = pd.read_csv(RES/'dichotomy'/'cells.csv')
print('\nlnS_json, first non-empty value:')
ex = next((v for v in cells.lnS_json.dropna() if str(v).strip() not in ('', '{}', '[]')), None)
print('  ', repr(ex)[:420])

def pairs(obj):
    """(T, lnS) pairs out of whatever shape lnS_json turns out to be."""
    out = []
    if isinstance(obj, dict):
        ykey = next((k for k in ('lnS','S','act','y') if k in obj), None)
        if 'T' in obj and ykey:
            try: return list(zip(map(float, obj['T']), map(float, obj[ykey])))
            except Exception: return []
        for k, v in obj.items():
            try: T = float(str(k).replace('T','').split(',')[0].split('|')[0].split('_')[0])
            except Exception: continue
            if isinstance(v, (int, float)): out.append((T, float(v)))
            elif isinstance(v, dict):
                out += [(T, float(w)) for w in v.values() if isinstance(w, (int, float))]
            elif isinstance(v, (list, tuple)):
                out += [(T, float(w)) for w in v if isinstance(w, (int, float))]
    elif isinstance(obj, (list, tuple)):
        for it in obj:
            if isinstance(it, (list, tuple)) and len(it) >= 2:
                try: out.append((float(it[0]), float(it[-1])))
                except Exception: pass
    return out

rows = []
for r in cells.itertuples():
    if not isinstance(r.lnS_json, str) or not r.lnS_json.strip(): continue
    try: obj = json.loads(r.lnS_json)
    except Exception: continue
    for T, y in pairs(obj):
        rows.append(dict(regime=r.regime, fam=r.fam, k=int(r.k), T=T, lnS=y))
raw = pd.DataFrame(rows)
print(f'parsed {len(raw)} (T, lnS) points'
      + (f"; k {sorted(raw.k.unique())}, T {sorted(raw['T'].unique())[:6]}..." if len(raw) else ''))

npan = 3 if len(raw) else 2
fig, ax = plt.subplots(1, npan, figsize=(3.75*npan, 3.15), constrained_layout=True)

a = ax[0]
for reg, fm, st in SER:
    s = fam[(fam.regime == reg) & (fam.family == fm)].sort_values('k')
    if not len(s): continue
    a.errorbar(s.k, s.slope, yerr=[s.slope-s.slope_lo, s.slope_hi-s.slope],
               capsize=3, lw=1.2, ms=5.5, label=f'{fm}, {reg}', **st)
a.plot(ks, np.ones_like(ks), color='0.55', lw=1.0, ls=(0,(6,3)), zorder=0)
a.plot(ks, 1/ks,             color='0.55', lw=1.0, ls=(0,(1,2)), zorder=0)
a.annotate('$1$',   (ks[-1], 1.0),      fontsize=8.5, color='0.35', va='bottom', ha='right')
a.annotate('$1/k$', (ks[-1], 1/ks[-1]), fontsize=8.5, color='0.35', va='bottom', ha='right')
a.set_ylim(0, 1.3); a.set_xticks(ks.astype(int))
a.set_xlabel('lookahead depth $k$'); a.set_ylabel('slope of $\\ln S$ in $\\ln T$')
a.set_title('(a) horizon slope', fontsize=9.5)
a.legend(fontsize=7.5, frameon=False, loc='center left')

a = ax[1]
for reg, fm, st in SER:
    s = fam[(fam.regime == reg) & (fam.family == fm)].sort_values('k')
    if not len(s): continue
    a.errorbar(s.k, s.eta_coef, yerr=[s.eta_coef-s.eta_lo, s.eta_hi-s.eta_coef],
               capsize=3, lw=1.2, ms=5.5, **st)
a.plot(ks, 1/ks, color='0.55', lw=1.0, ls=(0,(1,2)), zorder=0)
a.annotate('$1/k$', (ks[-1], 1/ks[-1]), fontsize=8.5, color='0.35', va='bottom', ha='right')
a.set_ylim(0, 1.18); a.set_xticks(ks.astype(int))
a.set_xlabel('lookahead depth $k$'); a.set_ylabel('coefficient of $\\ln(1/\\eta)$')
a.set_title('(b) $\\eta$ coefficient', fontsize=9.5)

if len(raw):
    a  = ax[2]
    kk = max(raw.k.unique())
    MK = {('irreversible','chain'): ('o','-',INK), ('irreversible','grid'): ('s','-','white'),
          ('recoverable','chain'):  ('^','--',INK), ('recoverable','grid'):  ('D','--','white')}
    for (reg, fm), g in raw[raw.k == kk].groupby(['regime','fam']):
        m = g.groupby('T').lnS.mean().sort_index()
        mk, ls, fc = MK.get((reg, fm), ('o','-',INK))
        a.plot(m.index, m.values, marker=mk, ls=ls, mfc=fc, mec=INK,
               color=INK, lw=1.2, ms=5.5, label=f'{fm}, {reg}')
    a.set_xscale('log'); a.set_xlabel('horizon $T$ (log scale)')
    a.set_ylabel('measured $\\ln S$')
    a.set_title(f'(c) raw curves at $k={int(kk)}$', fontsize=9.5)
    a.legend(fontsize=7.5, frameon=False)

for a in ax: a.grid(alpha=.25, lw=.5); a.set_axisbelow(True)
fig.savefig(OUT/'f_dichotomy.pdf', bbox_inches='tight')
print(f'wrote {OUT/"f_dichotomy.pdf"}  ({npan} panels, 4 series)')

# f_bracket.pdf
print('\n' + '='*74); print('f_bracket.pdf'); print('='*74)
df = pd.read_csv(RES/'dichotomy'/'recoverable_bracket.csv')
df['gap']  = (df.hi - df.act) / (df.hi - df.lo)     # in band widths
df['gapln'] = df.hi - df.act                        # in ln units
print(f'{len(df)} rows; inside {int(((df.act>=df.lo)&(df.act<=df.hi)).sum())}/{len(df)}')
print(f'gap below the upper bound: {df.gap.min():.5f} .. {df.gap.max():.5f} band widths')
print(f'                            {df.gapln.min():.5f} .. {df.gapln.max():.5f} in ln units')
print(f'gap above the lower edge:  {(1-df.gap).min():.5f} .. {(1-df.gap).max():.5f} band widths')
print('\nper instance and depth:')
print(df.groupby(['inst','k']).agg(gap_min=('gap','min'), gap_max=('gap','max'),
                                   w_min=('width','min'), w_max=('width','max')).to_string())

lbl    = df.inst.astype(str) + ', $k=' + df.k.astype(str) + '$'
groups = list(dict.fromkeys(lbl))
MK     = {1000:'o', 2000:'s', 4000:'^'}
fig, ax = plt.subplots(figsize=(7.4, 3.2), constrained_layout=True)
ax.axhline(1.0, color='0.3', lw=1.0, ls=(0,(5,3)))
ax.text(len(groups)-0.45, 1.0, ' lower edge of the measured band',
        fontsize=7.5, color='0.3', va='center', ha='left')
for i, grp in enumerate(groups):
    sub = df[(lbl == grp).values]
    for T, mk in MK.items():
        s = sub[sub['T'] == T]
        if not len(s): continue
        off = {1000:-0.17, 2000:0.0, 4000:0.17}[T]
        for e, fc in ((s.eta.max(), 'white'), (s.eta.min(), INK)):
            ss = s[s.eta == e]
            ax.scatter(np.full(len(ss), i+off), ss.gap, marker=mk, s=26,
                       facecolor=fc, edgecolor=INK, linewidth=.8, zorder=3)
ax.set_yscale('log'); ax.set_ylim(df.gap.min()/3, 3.0)
ax.set_xlim(-0.6, len(groups)-0.4)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels(groups, rotation=26, ha='right', fontsize=7.5)
ax.set_ylabel('gap below the upper bound\n(in band widths)', fontsize=8.5)
h  = [plt.Line2D([],[],ls='',marker=m,mfc='white',mec=INK,ms=5,label=f'$T={T}$')
      for T, m in MK.items()]
h += [plt.Line2D([],[],ls='',marker='o',mfc=c,mec=INK,ms=5,label=l)
      for c, l in (('white','$\\eta=10^{-3}$'), (INK,'$\\eta=10^{-5}$'))]
ax.legend(handles=h, ncol=5, fontsize=7.5, frameon=False,
          loc='lower center', bbox_to_anchor=(0.5,-0.60))
ax.grid(axis='y', which='both', alpha=.25, lw=.5); ax.set_axisbelow(True)
fig.savefig(OUT/'f_bracket.pdf', bbox_inches='tight')
print(f'\nwrote {OUT/"f_bracket.pdf"}  (log gap axis)')
print('\nRe-run cell 28.')
