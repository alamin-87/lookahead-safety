# notebook cell 160
# collect the final figures, check each one, zip
import shutil, pathlib, datetime, zipfile
ROOT = pathlib.Path('.')
SRC  = ROOT/'paper_figures'
DST  = ROOT/'figures_final'; DST.mkdir(parents=True, exist_ok=True)

FIGS = ['f_abstract.pdf', 'f_dichotomy.pdf', 'f_levels.pdf',
        'f_bracket.pdf', 'f4_compute_curve.pdf']

try:
    from pypdf import PdfReader
except ImportError:
    try:    from PyPDF2 import PdfReader
    except ImportError: PdfReader = None

print(f'{"file":26s} {"KB":>8} {"pg":>3}  modified')
print('-'*62)
ok, missing = [], []
for f in FIGS:
    s = SRC/f
    if not s.exists():
        missing.append(f); print(f'{f:26s} {"--":>8} {"--":>3}  MISSING'); continue
    kb = s.stat().st_size/1024
    mt = datetime.datetime.fromtimestamp(s.stat().st_mtime).strftime('%Y-%m-%d %H:%M')
    pg = len(PdfReader(str(s)).pages) if PdfReader else '?'
    flag = '  <-- suspiciously small' if kb < 4 else ''
    print(f'{f:26s} {kb:8.1f} {str(pg):>3}  {mt}{flag}')
    shutil.copy2(s, DST/f); ok.append(f)

z = ROOT/'figures_final.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in ok: zf.write(DST/f, f)
print('-'*62)
print(f'copied {len(ok)} into {DST.relative_to(ROOT)}/   ->  {z.name} '
      f'({z.stat().st_size/1024:.1f} KB)')
if missing: print('MISSING:', ', '.join(missing))
