"""Sanity check of a freshly built terminal page before it is published."""
import os, sys

p = sys.argv[1] if len(sys.argv) > 1 else 'seasonality.html'
errors = []
if not os.path.exists(p):
    sys.exit(f'{p} missing')
size = os.path.getsize(p)
s = open(p, encoding='utf-8').read()
if size <= 800_000:
    errors.append(f'too small: {size} bytes')
for need in ('const RAW =', 'const COTSIG='):
    if need not in s:
        errors.append(f'missing {need!r}')
for ph in ('/*DATA*/', '/*COT*/', '/*TFF*/', '/*COTSIG*/'):
    if ph in s:
        errors.append(f'placeholder left: {ph}')
if errors:
    sys.exit('Page check failed: ' + '; '.join(errors))
print(f'Page check OK ({size} bytes)')
