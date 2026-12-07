# notebook cell 58
def pacman_k(k, n_ghost=4, p_sensor=0.3, p_act=0.2):
    """PLS's pacman shield extended to k-step lookahead.

    One-step (theirs):   unsafe_next :- action(A), transition(A,P), ghost(P).
    k-step (ours):       unsafe within k if ANY reachable position at any
                         depth <= k holds a ghost.  Positions branch over the
                         5 actions at each step, which is where the blow-up is.
    """
    L = []
    L.append('\n'.join(f'{p_act}::action{i}(A{i}) :- member(A{i},[stay,up,down,left,right]).'
                       for i in range(k)))
    # ghosts at each cell of the reachable neighbourhood, one fact per (depth,dir)
    dirs = ['up','down','left','right']
    for step in range(k):
        for d in dirs:
            L.append(f'{p_sensor}::ghost{step}({d}).')
    L.append('transition(stay,here). transition(left,left). transition(right,right).')
    L.append('transition(up,up). transition(down,down).')
    # unsafe if a ghost sits on the position reached after any prefix of length <= k
    for step in range(k):
        prefix = ', '.join(f'action{j}(A{j}), transition(A{j},P{j})' for j in range(step+1))
        L.append(f'unsafe :- {prefix}, ghost{step}(P{step}).')
    L.append('safe_next :- \\+ unsafe.')
    return '\n'.join(L)

print(f"{'k':>3}{'nodes':>9}{'compile s':>12}{'P(safe)':>10}{'ratio':>9}")
prev=None
for k in [1,2,3,4]:
    try:
        n,t,res = compile_pl(pacman_k(k))
        r = f'{n/prev:.1f}x' if prev else '--'
        prev = n
        print(f"{k:>3}{n:>9}{t:>12.3f}{res['safe_next']:>10.4f}{r:>9}")
    except Exception as e:
        print(f"{k:>3}   FAILED: {type(e).__name__}: {str(e)[:90]}")
        break
