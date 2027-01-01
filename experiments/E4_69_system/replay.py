"""Manager for a separately sandboxed, label-free reader. Score in a later job."""
import hashlib
import json
from pathlib import Path
import random
import secrets
import subprocess
import sys

from .core import require


def main(prev, out, command):
    require(command[0] == 'bwrap' and '--unshare-net' in command, 'sandbox')
    seed = secrets.randbits(128)
    order = list(range(40))
    random.Random(seed).shuffle(order)
    (out/'order.json').write_text(json.dumps(dict(seed=seed, order=order)))
    with (out/'stream.jsonl').open('xb') as f:
        for i in order:
            raw = (prev/'requests'/f'{i:03}.npz').read_bytes()
            item = subprocess.run(command, input=len(raw).to_bytes(8, 'big')+raw,
                                  stdout=subprocess.PIPE, check=True)
            require(len(item.stdout.splitlines()) == 1, 'one response')
            f.write(item.stdout)
            f.flush()
    rows = (out/'stream.jsonl').read_bytes().splitlines()
    require(len(rows) == len(order), 'incomplete replay')
    indexed = [None]*len(order)
    for i, row in zip(order, rows, strict=True):
        record = json.loads(row)
        require([r['fold'] for r in record] == list(range(4)), 'fold order')
        indexed[i] = record
    raw = json.dumps(indexed, sort_keys=True, allow_nan=False).encode()
    with (out/'sealed.json').open('xb') as f:
        f.write(raw)
    print('prediction sha256', hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
