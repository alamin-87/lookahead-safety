# notebook cell 153
# put all four paper figures in ONE folder: figures_final/
import os, glob, shutil, time, pathlib, zipfile
ROOT  = pathlib.Path('.')
FINAL = ROOT/'figures_final'; FINAL.mkdir(parents=True, exist_ok=True)

NEED = ['f_abstract.pdf',        # graphical abstract, Section 1
        'f_dichotomy.pdf',       # Figure 2, Section 6.2
        'f4_compute_curve.pdf',  # Figure 3, Section 6.3
        'f_levels.pdf']          # Figure 4, Section 6.4

print(f'target: {FINAL}\n')
found, missing = {}, []
for name in NEED:
    cands = [p for p in glob.glob(f'./**/{name}', recursive=True)
             if 'figures_final' not in p]
    if not cands:
        missing.append(name); print(f'  {name:<24} MISSING'); continue
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    src = cands[0]
    shutil.copy2(src, FINAL/name); found[name] = src
    print(f'  {name:<24} <- {src.replace("","")}')
    print(f'  {"":<24}    {os.path.getsize(src):,} bytes, '
          f'{time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(src)))}'
          + (f'   ({len(cands)} copies on Drive, newest taken)' if len(cands) > 1 else ''))

print(f'\n{len(found)}/4 collected into figures_final/')
if missing:
    print('still to generate: ' + ', '.join(missing))

# a zip, so all four come down in one click
zp = ROOT/'figures_final.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(FINAL.glob('*.pdf')): z.write(f, f.name)
print(f'\nzipped -> {zp}  ({os.path.getsize(zp):,} bytes)')
print('\ncontents of figures_final/:')
for f in sorted(FINAL.iterdir()):
    print(f'  {f.name:<24} {os.path.getsize(f):>9,} bytes  '
          f'{time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(f)))}')
