"""C53. Isolated CPU inference on the already exposed P1 development overlap."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .core import require
from .window import checked, write


def run(out, jobs, bank, command):
    require(command[0] == 'bwrap' and '--unshare-net' in command and '--clearenv' in command,
            'isolation')
    prep, cache, prior = [Path((bank / d / 'run').read_text().strip())
                          for d in ('e469prepare2', 'e469cache2', 'e469trails1')]
    partition = Path((jobs / 'm68group1/run').read_text().strip()) / 'partition.npz'
    for d in (prep, cache, prior, partition.parent):
        require((d / 'exit').read_text().strip() == '0', 'parent exit')
    checked((prep / 'inventory.sha256').read_bytes(),
            'da5f9b79d4654747ba25b9b2866b04be16dcc58317c6614355dada5cc3a8712b')
    subprocess.run(['sha256sum', '--quiet', '-c', 'inventory.sha256'], cwd=prep, check=True)
    index = json.loads(checked((cache / 'private.json').read_bytes(),
                       '7c6257253f3be9f14e158d10e73e6d46cf4f52ba3f12bc87c82c6b171cc4eb6e'))
    with np.load(io.BytesIO(checked(partition.read_bytes(),
                 '7877ded5105489f3f65adcf9c664480e8191d9bf22d12435b91aace13ab5c81d'))) as data:
        folds = data['fold']
    mapping = {}
    for s, row in enumerate(index[:20]):
        if row[4]:
            j, = row[4]
            mapping[s] = int(folds[j])
    require(set(mapping) == {10, 11, 12, 13, 16, 17, 18, 19} and
            all(mapping[s ^ 1] == f for s, f in mapping.items()), 'P1 match')
    assets = [*sorted((prior / 'extra').glob('*.pt')), *sorted((prep / 'weights').iterdir())]
    for s in mapping:
        assets.extend(prior / f'item{s}' / k for k in ('history.pt', 'rgb.npy'))
    def hashes():
        return {str(a): hashlib.sha256(a.read_bytes()).hexdigest() for a in assets}
    inputs = hashes()
    write(out / 'assets.json', inputs)
    write(out / 'command.json', command)
    manifest = {}
    for s, fold in mapping.items():
        for i in (2*s, 2*s+1):
            cmd = command + ['--ro-bind', str(prep / 'weights'), '/weights',
                             '--ro-bind', str(prior / 'extra'), '/extra',
                             '--ro-bind', str(prior / f'item{s}'), '/item',
                             '--ro-bind', str(prep / 'requests' / f'{i:03}.npz'), '/request.npz',
                             '/env/bin/python', '-B', '-m', 'experiments.E4_69_system.implicit_v2',
                             str(fold)]
            result = subprocess.check_output(cmd)
            with (out / f'pred{i}.npz').open('xb') as f:
                f.write(result)
            manifest[i] = dict(fold=fold, sha256=hashlib.sha256(result).hexdigest())
            print('sealed', i, fold, flush=True)
    require(hashes() == inputs, 'input drift')
    write(out / 'sealed.json', manifest)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:4]), sys.argv[4:])
