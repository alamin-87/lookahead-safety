# notebook cell 120
import os, glob
hits = [os.path.dirname(p) for p in
        glob.glob('./**/section6_2_convergence.py', recursive=True)]
assert hits, 'section6_2_convergence.py not found; add its folder to the path'
print('found:', hits[0])
%cd {hits[0]}
!python section6_2_convergence.py
