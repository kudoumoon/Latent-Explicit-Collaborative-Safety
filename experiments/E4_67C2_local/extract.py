"""Re-open only old-slot local features from previously SHA-verified HY archives."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67CR_inventory.extract import require, sha, PINS


def pool(t, slots):
    cells = t.reshape(slots, 15, 2, 26, 2, -1).double().mean((2, 4))
    return cells.flatten(0, 2).numpy()


def main(out, panel, pilot, rest, verified):
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'cpu')
    require(sha(verified/'features.json') ==
            'e1525bf56e317352f5f5f032a383f3715114333945a4d13b7d4cccd87fb89177'
            and sha(panel/'panel.json') ==
            '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375', 'pin')
    # C0-R verified every byte. Require unchanged inode metadata since before that scan.
    cutoff = datetime.fromisoformat('2026-12-24T15:41:27+00:00').timestamp()
    inputs = json.loads((panel/'panel.json').read_bytes())['inputs']
    rows = {}
    for root, pin in zip([pilot, rest], PINS, strict=True):
        require(sha(root/'done.json') == pin, 'receipt')
        for key, h in json.loads((root/'done.json').read_bytes())['records'].items():
            i = int(key)
            n, height, width = inputs[i]['shape']
            if n == 13 or (height, width) != (480, 832):
                continue
            name = f'{i:03d}'
            meta = root/(name+'.json')
            require(sha(meta) == h, 'descriptor')
            d = json.loads(meta.read_bytes())
            require(d['source'] == inputs[i]['file'] and d['index'] == i and
                    d['slots'] == 1+(n-1)//4, 'binding')
            path = root/(name+'.pt')
            st = path.stat()
            require(st.st_size == d['bytes'] and max(st.st_ctime, st.st_mtime) < cutoff, 'archive')
            x = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
            b = x['blocks'][33]
            m = d['slots']-5
            s = slice(1560, (m+1)*1560)
            data = dict(H=pool(b['hidden'][s], m), C=pool(b['attention'][0, s], m),
                        P=pool(b['q'][1, :, s].transpose(0, 1), m),
                        V=pool(x['latent'][0, :, 1:m+1].permute(1, 2, 3, 0), m))
            require(all(v.shape == (390*m, 32 if k == 'V' else 2048) and
                        np.isfinite(v).all() for k, v in data.items()), 'features')
            require(st.st_ctime_ns == path.stat().st_ctime_ns, 'concurrent write')
            target = out/(name+'.npz')
            with target.open('xb') as f:
                np.savez(f, **data)
            rows[name] = dict(source=d['source'], pin=d['sha'], sha=sha(target), slots=m)
            print(name, m, flush=True)
    require(len(rows) == 51, 'scope')
    (out/'index.json').write_text(json.dumps(rows))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
