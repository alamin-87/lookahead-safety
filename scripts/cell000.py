# notebook cell 0
BASE = '.'
import os, sys
for d in ['code', 'results', 'logs', 'figures']:
    os.makedirs(f'{BASE}/{d}', exist_ok=True)
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
print(os.listdir(f'{BASE}/code'))
