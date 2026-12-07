# notebook cell 107
import pathlib, shutil
d = pathlib.Path(BASE)/'results'/'e1_gate_shapes'
dup = d/'eef5f79282c5 (1).json'
if dup.exists(): dup.unlink(); print('duplicate removed')

# the two figures the paper cites, into a folder to download
out = pathlib.Path(BASE)/'paper_figures'; out.mkdir(exist_ok=True)
for src, dst in [('dichotomy/f_dichotomy.pdf', 'f_dichotomy.pdf'),
                 ('compute_curve/f4_compute_curve.pdf', 'f4_compute_curve.pdf')]:
    shutil.copy(pathlib.Path(BASE)/'results'/src, out/dst)
print('\nfigures ready in paper_figures/:')
for f in sorted(out.iterdir()): print(f'   {f.name}  {f.stat().st_size:,} bytes')
print('\ndownload both and drop them into latex/figures/, then rebuild.')
