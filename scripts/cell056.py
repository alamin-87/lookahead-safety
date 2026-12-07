# notebook cell 56
for f in ['pacman_ghosts.pl', 'carracing_grass.pl']:
    p = f'/content/pls/examples/train_a_policy/data/{f}'
    src = open(p).read()
    print(f'{"="*70}\n{f}   ({len(src)} chars, {len(src.splitlines())} lines)\n{"="*70}')
    print(src[:2500])
    if len(src) > 2500: print(f'\n... [{len(src)-2500} more chars]')
    print()
