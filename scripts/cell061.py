# notebook cell 61
def compile_pl(src, queries=('safe_next',)):
    full = src + '\n' + '\n'.join(f'query({q}).' for q in queries)
    t0 = time.time()
    lf = LogicFormula.create_from(PrologString(full))
    ev = get_evaluatable().create_from(lf)
    t1 = time.time()
    res = {str(k): v for k, v in ev.evaluate().items()}   # Term -> str
    return len(ev), t1-t0, res

print(f"{'k':>3}{'nodes':>9}{'compile s':>12}{'P(safe)':>10}{'ratio':>9}")
prev=None; rowsE4=[]
for k in [1,2,3,4,5,6]:
    try:
        n,t,res = compile_pl(pacman_k(k))
        r = f'{n/prev:.1f}x' if prev else '--'
        prev = n
        rowsE4.append(dict(k=k, nodes=n, compile_s=t, p_safe=res['safe_next']))
        print(f"{k:>3}{n:>9}{t:>12.3f}{res['safe_next']:>10.4f}{r:>9}")
    except Exception as e:
        print(f"{k:>3}   FAILED: {type(e).__name__}: {str(e)[:100]}")
        break
