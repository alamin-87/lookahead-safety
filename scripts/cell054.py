# notebook cell 54
# E4, step 1: can ProbLog run here at all, and does PLS's circuit match theirs?
!git clone -q https://github.com/wenchiyang/pls /content/pls 2>&1 | tail -2
!ls /content/pls

print('\n--- requirements ---')
!cat /content/pls/requirements.txt 2>/dev/null || echo '(no requirements.txt)'

print('\n--- problog ---')
!pip install -q problog 2>&1 | tail -3
import problog
print('problog', problog.version.version)

# smallest possible end-to-end test: compile a tiny program and read its size
from problog.program import PrologString
from problog.formula import LogicFormula
from problog.sdd_formula import SDD
from problog import get_evaluatable

src = """
0.3::hazard(1). 0.3::hazard(2). 0.3::hazard(3).
crash :- hazard(1), hazard(2).
crash :- hazard(3).
safe :- \\+crash.
query(safe).
"""
lf = LogicFormula.create_from(PrologString(src))
ev = get_evaluatable().create_from(lf)
print('\ncompiled ok, P(safe) =', ev.evaluate())
print('circuit nodes      =', len(ev))
