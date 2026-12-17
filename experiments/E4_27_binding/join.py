"""Bind retained witnesses to exact B33 values, report wider context sensitivity."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import ledgers, table, check, write, SEEDS, WORLDS
from experiments.E4_29_increment.fit import bf
from .bind import MM, address


def main():
    root = Path(os.environ['FEATURES'])
    raw = Path(os.environ['ADDRESSES']).read_bytes()
    check(sha256(raw).hexdigest() == '9f9dfb81323d09b67e032d30fca132882c453a7c7f3ad03bc7df9ff8fce2678d',
          'address ledger')
    logs = iter(raw.splitlines())
    writes = table(ledgers()[0], 'write', 'seed world')
    rows, changes = [], []
    for s in SEEDS:
        bank = []
        for w in WORLDS:
            row = json.loads(next(logs))
            check(row['seed'] == s and row['world'] == w, 'address order')
            x = bf(root/f'b33_{s}_{w}.npy', (4, 30, 52, 2048), writes[s,w]['hidden'][3])
            bank.append(x)
            hits = {}
            for r in row['records']:
                obs = r['source']
                k = tuple(address(obs['tick'], obs['pixel']))
                check(r['token'] == list(k), 'ray')
                flat = np.ravel_multi_index(k, (4, 30, 52))
                check(np.array_equal(x[k], x.reshape(-1, 2048)[flat]), 'address')
                hits[int(flat)] = sha256(x[k].tobytes()).hexdigest()
            check(len(row['records']) == len(MM)*2, 'sweep count')
            rows.append(dict(seed=s, world=w, unique=len(hits), fp32_exact=hits))
        for j in (1, 2):
            for a, c in ((0, j), (3-j, 3)):
                diff = bank[c]-bank[a]
                if j == 2:
                    diff = diff[:, :, ::-1]
                def rms(x):
                    return float(np.sqrt(np.mean(np.square(x, dtype=float))))
                changes.append(dict(seed=s, off=WORLDS[a], on=WORLDS[c], side=j,
                                    same=rms(diff[1:3, :, :8]), opposite=rms(diff[1:3, :, -8:]),
                                    center=rms(diff[1:3, :, 8:-8]), other_time=rms(diff[[0, 3]])))
    check(next(logs, None) is None, 'extra addresses')
    write(root, 'joined.jsonl', rows)
    write(root, 'spread.jsonl', changes)


if __name__ == '__main__':
    main()
