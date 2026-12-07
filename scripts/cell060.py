# notebook cell 60
src = pacman_k(1)
full = src + '\nquery(safe_next).\nquery(unsafe).'
lf = LogicFormula.create_from(PrologString(full))
ev = get_evaluatable().create_from(lf)
res = ev.evaluate()
print('raw result:', res)
print('keys:', [str(k) for k in res.keys()])
print('nodes:', len(ev))
