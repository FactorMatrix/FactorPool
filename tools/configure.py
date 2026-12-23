#!/usr/bin/env python3
"""Create only FactorPool-owned local configuration; never overwrite secrets."""
import argparse
from pathlib import Path
import secrets

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--state-dir', default='/home/quant/colorful-data/FactorPool-data')
p.add_argument('--fqdb-root', default='/home/quant/colorful-data/FreeQuantDB')
p.add_argument('--release', default='dev')
a = p.parse_args()
env = root / '.env'
existing = dict(line.split('=', 1) for line in env.read_text().splitlines()
                if '=' in line and not line.lstrip().startswith('#')) if env.exists() else {}
state = Path(existing.get('FACTORPOOL_STATE_DIR', a.state_dir))
state.mkdir(parents=True, exist_ok=True, mode=0o700)
(state / 'matrices').mkdir(exist_ok=True, mode=0o700)
if not env.exists():
    env.write_text(
        f'FACTORPOOL_DB_PASSWORD={secrets.token_hex(32)}\n'
        f'FACTORPOOL_INTERNAL_TOKEN={secrets.token_hex(32)}\n'
        f'FACTORPOOL_STATE_DIR={state}\n'
        f'FACTORPOOL_FQDB_ROOT={a.fqdb_root}\n'
        f'FACTORPOOL_RELEASE={a.release}\n'
        f'FACTORPOOL_PORT=8088\n'
    )
    env.chmod(0o600)
elif not any(line.startswith('FACTORPOOL_INTERNAL_TOKEN=') for line in env.read_text().splitlines()):
    with env.open('a') as stream:
        stream.write(f'\nFACTORPOOL_INTERNAL_TOKEN={secrets.token_hex(32)}\n')
    env.chmod(0o600)
print('FactorPool configuration ready; existing configuration preserved.')
