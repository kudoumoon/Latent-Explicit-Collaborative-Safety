"""Replay the released HY-only reader against sealed development outputs."""
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .window import checked, require, write


def run(out, original, bank, cmd):
    require(cmd[0] == 'bwrap' and '--unshare-net' in cmd and '--clearenv' in cmd, 'sandbox')
    prep, prior = [Path((bank / d / 'run').read_text().strip())
                   for d in ('e469prepare2', 'e469trails1')]
    inventory = checked((prep / 'inventory.sha256').read_bytes(),
        'da5f9b79d4654747ba25b9b2866b04be16dcc58317c6614355dada5cc3a8712b')
    req = dict(line.split('  ')[::-1] for line in inventory.decode().splitlines())
    parent = json.loads((original / 'sealed.json').read_bytes())
    pins = json.loads((original / 'assets.json').read_bytes())
    report = []
    for idx, ref in parent.items():
        folder = prior / f'item{int(idx)//2}'
        path = f'requests/{int(idx):03}.npz'
        attested = {name:pins[str(folder / name)] for name in ('rgb.npy', 'history.pt')}
        attested['request.npz'] = req[path]
        command = cmd + ['--ro-bind', str(prep / 'weights'), '/weights',
                         '--ro-bind', str(prior / 'extra'), '/extra',
                         '--ro-bind', str(folder), '/item',
                         '--ro-bind', str(prep / path), '/request.npz',
                         '--ro-bind', str(Path('configs/implicit').resolve()), '/work/configs/implicit',
                         '/env/bin/python', '-B', '-m', 'experiments.E4_69_system.v2_release',
                         str(ref['fold']), json.dumps(attested)]
        raw = subprocess.check_output(command)
        with (out / f'release{idx}.npz').open('xb') as f:
            f.write(raw)
        old = checked((original / f'pred{idx}.npz').read_bytes(), ref['sha256'])
        with np.load(io.BytesIO(raw)) as new, np.load(io.BytesIO(old)) as previous:
            record = json.loads(previous['record'].item())['hy']
            del record['checks']
            require(json.loads(new['record'].item()) == record, 'unchanged HY-only prediction')
            fields = [k for k in previous if '_hy' in k]
            require(len(fields) == 6 and set(new) == set(fields + ['record']) and
                    all(np.array_equal(previous[k], new[k]) for k in fields), 'unchanged fields')
        report.append(int(idx))
        print('release parity', idx, flush=True)
    require(len(report) == 16, 'P1 matched requests')
    write(out / 'release.json', report)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:4]), sys.argv[4:])
