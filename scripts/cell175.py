# notebook cell 175
# collect the four figures and check each one
import datetime, pathlib, shutil, subprocess, sys, zipfile
try: import fitz
except ImportError:
    subprocess.run([sys.executable,'-m','pip','install','-q','pymupdf'], check=False)
    import fitz
from PIL import Image
import numpy as np

ROOT = pathlib.Path('.')
SRC  = ROOT/'paper_figures'
DST  = ROOT/'figures_final'; DST.mkdir(parents=True, exist_ok=True)
PREV = SRC/'preview'; PREV.mkdir(parents=True, exist_ok=True)

FIGS = ['f_dichotomy.pdf', 'f4_compute_curve.pdf', 'f_levels.pdf', 'f_bracket.pdf']
MUST = {
    'f_dichotomy.pdf':      ['(a)', '(b)'],
    'f4_compute_curve.pdf': ['5.24'],
    'f_levels.pdf':         ['ratio applied at each level', 'product versus maximum',
                             'geometric mean'],
    'f_bracket.pdf':        ['below the upper bound'],
}
MUST_NOT = {
    'f_dichotomy.pdf': ['(c)'],
    'f_bracket.pdf':   ['lower bound', 'band widths', 'falls in the band'],
    'f_levels.pdf':    ['normalised', 'per-state', 'unnormalised'],
}

print('='*80); print('collect'); print('='*80)
ok, missing = [], []
for f in FIGS:
    s = SRC/f
    if not s.exists(): missing.append(f); print(f'  {f:<24} MISSING in paper_figures/'); continue
    shutil.copy2(s, DST/f); ok.append(f)
    print(f'  {f:<24} {s.stat().st_size/1024:>7.1f} KB   '
          f'{datetime.datetime.fromtimestamp(s.stat().st_mtime):%Y-%m-%d %H:%M}')
for q in sorted(DST.glob('*.pdf')):
    if q.name not in FIGS: q.unlink(); print(f'  removed stale {q.name}')
z = ROOT/'figures_final.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zf:
    for f in ok: zf.write(DST/f, f)
print(f'\n{len(ok)} in figures_final/  ->  {z.name} ({z.stat().st_size/1024:.1f} KB)')
if missing: print('MISSING:', ', '.join(missing))

print('\n' + '='*80); print('verify'); print('='*80)
bad = []
for f in ok:
    p = DST/f
    d = fitz.open(str(p)); pg = d[0]; txt = pg.get_text()
    strings = [s.strip() for s in txt.split('\n') if s.strip()]
    png = PREV/(f[:-4]+'.png'); pg.get_pixmap(dpi=150).save(str(png))
    a = np.asarray(Image.open(png).convert('RGB')).astype(int)
    ncol = int(((a.max(axis=2)-a.min(axis=2)) > 12).sum())
    print(f'\n{f}   {len(d)} page(s)   {pg.rect.width:.0f}x{pg.rect.height:.0f} pt   '
          f'non-grey pixels: {ncol}')
    if ncol: bad.append(f'{f}: colour')
    low = txt.lower()
    for s in MUST.get(f, []):
        hit = s.lower() in low
        print(f'   must have {s!r}: {"yes" if hit else "NO -- MISSING"}')
        if not hit: bad.append(f'{f}: missing {s!r}')
    for s in MUST_NOT.get(f, []):
        hit = s.lower() in low
        print(f'   must not have {s!r}: {"STILL PRESENT" if hit else "clear"}')
        if hit: bad.append(f'{f}: still has {s!r}')
    print(f'   {len(strings)} text strings: ' + ' | '.join(strings[:14])
          + (' | ...' if len(strings) > 14 else ''))
    d.close()

print('\n' + '='*80)
print('ALL FOUR CLEAN' if not bad else 'PROBLEMS:\n  ' + '\n  '.join(bad))
print(f'PNGs in {PREV.relative_to(ROOT)}/ for inspection.')
