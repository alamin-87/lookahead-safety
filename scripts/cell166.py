# notebook cell 166
# open all five figures and check them, rather than trust mtimes
import pathlib, subprocess, sys
try:
    import fitz
except ImportError:
    subprocess.run([sys.executable,'-m','pip','install','-q','pymupdf'], check=False)
    import fitz
from PIL import Image
import numpy as np

ROOT = pathlib.Path('.')
SRC  = ROOT/'paper_figures'
PREV = SRC/'preview'; PREV.mkdir(parents=True, exist_ok=True)

FIGS = ['f_abstract.pdf', 'f_dichotomy.pdf', 'f_levels.pdf',
        'f_bracket.pdf', 'f4_compute_curve.pdf']

# what the revisions require of each figure
MUST = {
    'f_bracket.pdf':        ['below the upper bound'],
    'f_dichotomy.pdf':      ['(a)', '(b)'],
    'f_levels.pdf':         ['2729'],
    'f4_compute_curve.pdf': ['5.24'],
}
MUST_NOT = {
    'f_bracket.pdf':   ['lower bound', 'band widths', 'where $\\ln S$', 'falls in the band'],
    'f_dichotomy.pdf': ['(c)'],
}

for f in FIGS:
    p = SRC/f
    print('='*78)
    if not p.exists():
        print(f'{f}  MISSING'); continue
    d  = fitz.open(str(p))
    pg = d[0]
    txt = pg.get_text()
    strings = [s.strip() for s in txt.split('\n') if s.strip()]
    print(f'{f}   {p.stat().st_size/1024:.1f} KB   {len(d)} page(s)   '
          f'{pg.rect.width:.0f}x{pg.rect.height:.0f} pt')

    # greyscale test on the rendered pixels
    png = PREV/(f[:-4] + '.png')
    pix = pg.get_pixmap(dpi=150); pix.save(str(png))
    a = np.asarray(Image.open(png).convert('RGB')).astype(int)
    spread = a.max(axis=2) - a.min(axis=2)
    ncol = int((spread > 12).sum())
    print(f'  rendered -> {png.relative_to(ROOT)}   '
          f'non-grey pixels: {ncol}'
          + ('' if ncol == 0 else f'  (max channel spread {spread.max()})'))
    if ncol:
        ys, xs = np.where(spread > 12)
        for y, x in list(zip(ys, xs))[:4]:
            print(f'      e.g. at ({x},{y}) rgb {tuple(a[y,x])}')

    print(f'  {len(strings)} text strings:')
    for s in strings: print(f'      {s}')

    low = txt.lower()
    for s in MUST.get(f, []):
        print(f'  must have {s!r}: {"yes" if s.lower() in low else "NO -- MISSING"}')
    for s in MUST_NOT.get(f, []):
        print(f'  must not have {s!r}: {"NO -- STILL PRESENT" if s.lower() in low else "clear"}')
    d.close()

print('='*78)
print(f'PNGs are in {PREV.relative_to(ROOT)}/ for inspection.')
