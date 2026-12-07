# notebook cell 57
from problog.program import PrologString
from problog.formula import LogicFormula
from problog import get_evaluatable
import time, re

def compile_pl(src, queries=('safe_next',), evidence=None):
    """return (nodes, compile_seconds, result)"""
    full = src + '\n' + '\n'.join(f'query({q}).' for q in queries)
    t0 = time.time()
    lf = LogicFormula.create_from(PrologString(full))
    ev = get_evaluatable().create_from(lf)
    t1 = time.time()
    return len(ev), t1-t0, ev.evaluate()

base = '/content/pls/examples/train_a_policy/data'
for f in ['pacman_ghosts.pl', 'carracing_grass.pl']:
    src = open(f'{base}/{f}').read()
    # the sensor/action probabilities are placeholders; ground them
    g = re.sub(r'action\(\d\)::', '0.2::', src)
    g = re.sub(r'sensor_value\(\d\)::', '0.3::', g)
    try:
        n, t, res = compile_pl(g)
        print(f'{f:<24} nodes {n:>6}   compile {t:>6.3f}s   {res}')
    except Exception as e:
        print(f'{f:<24} FAILED: {type(e).__name__}: {e}')
