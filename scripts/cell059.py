# notebook cell 59
def pacman_k(k, p_sensor=0.3):
    """PLS's pacman shield extended to k-step lookahead, in their own style:
    actions as annotated disjunctions, ghosts as probabilistic facts, one
    unsafe rule per depth."""
    A = ['stay','up','down','left','right']
    dirs = ['up','down','left','right']
    L = []
    for step in range(k):
        L.append(';\n'.join(f'0.2::action{step}({a})' for a in A) + '.')
    for step in range(k):
        for d in dirs:
            L.append(f'{p_sensor}::ghost{step}({d}).')
    L.append('transition(stay,here).')
    for d in dirs:
        L.append(f'transition({d},{d}).')
    for step in range(k):
        prefix = ', '.join(f'action{j}(A{j}), transition(A{j},P{j})'
                           for j in range(step+1))
        L.append(f'unsafe :- {prefix}, ghost{step}(P{step}).')
    L.append('safe_next :- \\+ unsafe.')
    return '\n'.join(L)

print(pacman_k(2))
print('\n' + '='*60 + '\n')
print(f"{'k':>3}{'nodes':>9}{'compile s':>12}{'P(safe)':>10}{'ratio':>9}")
prev=None
for k in [1,2,3,4,5]:
    try:
        n,t,res = compile_pl(pacman_k(k))
        r = f'{n/prev:.1f}x' if prev else '--'
        prev = n
        print(f"{k:>3}{n:>9}{t:>12.3f}{res['safe_next']:>10.4f}{r:>9}")
    except Exception as e:
        print(f"{k:>3}   FAILED: {type(e).__name__}: {str(e)[:100]}")
        break
