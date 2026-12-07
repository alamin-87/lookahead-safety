# notebook cell 55
import subprocess, pathlib, re

print('--- .pl files in the repo ---')
!find /content/pls -name '*.pl' | head -20

print('\n--- files mentioning shield/lookahead/safe ---')
!grep -rl --include='*.py' -iE 'problog|\.pl\b|shield' /content/pls | head -20

print('\n--- repo tree, two levels ---')
!find /content/pls -maxdepth 2 -type d | head -25

print('\n--- anything that looks like a safety program ---')
for pat in ['*.pl', '*shield*', '*safety*']:
    out = subprocess.run(['find','/content/pls','-iname',pat],
                         capture_output=True, text=True).stdout.strip()
    if out: print(f'\n[{pat}]'); print(out[:1200])
