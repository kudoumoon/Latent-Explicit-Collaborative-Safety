"""Offline census of measured points outside old addresses. Does not change decisions."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C5_value.geometry import INPUT, PANEL, check, sha
from experiments.E4_67C5_value.evaluate import closed, GEO
from experiments.E4_67C4_safety.fixtures import F, LENGTHS, EPS, Body


def main(out, pack, geo):
    check(sha(geo/'index.json') == GEO and sha(pack/'index.json') == INPUT and
          sha(pack/'panel.json') == PANEL, 'pin')
    meta = json.loads((pack/'panel.json').read_bytes())
    rows = []
    y, x = np.indices((480, 832))
    for i, (r, a, b) in enumerate(zip(meta, closed(geo, 'features'), closed(geo, 'labels'), strict=True)):
        if not r['event'].startswith('move'):
            continue
        s = int(r['event'][-1])
        obs, fresh = pack/f'{i:03d}.npz', pack/f'new{i:03d}.npz'
        check(sha(obs) == r['obs'] and sha(fresh) == r['audit'], 'raw')
        with np.load(obs) as o, np.load(fresh) as z:
            d, axis = z['fresh'], o['axes'][s]
        # Fixed registered pose at tick 8, eye at (0, -.30, 1), looking along +y.
        px, py = (x-415.5)*d/F, d-.30
        height = np.maximum(0., np.abs((y-239.5)*d/F)-Body.half)
        tile = (y//32)*26+x//32 == a['loc'][s]
        for j, length in enumerate(LENGTHS):
            u = np.clip(px*axis[0]+py*axis[1], 0., length)
            inside = (px-u*axis[0])**2+(py-u*axis[1])**2+height**2 < (Body.radius-EPS)**2
            local = int((inside & tile).sum())
            check(local == b['tiles'][s]['count'][j], 'recount')
            rows.append(dict(group=i//7, side=s, length=length, full=int(inside.sum()), local=local,
                             truth=b['truth'][s][j], original=a['query'][s][j]['decision']))
    check(len(rows) == 144, 'moves')
    misses = [v for v in rows if v['full'] > 0 and v['local'] == 0]
    false = [v for v in misses if v['truth'] == 'PENETRATION' and v['original'] == 'PASS']
    summary = dict(rows=len(rows), full=sum(v['full'] > 0 for v in rows),
                   out_of_tile=len(misses), histories=len({(v['group'], v['side']) for v in misses}),
                   residual=len(false), remaining_points=[v['full'] for v in false])
    (out/'private.json').write_text(json.dumps(rows))
    (out/'summary.json').write_text(json.dumps(summary))
    print(summary)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
