"""Paired factorial contrasts on BF16 outputs. No threshold or classification."""
import json
from pathlib import Path
import sys

import torch

from .factors import CELLS, ORDER
from experiments.E4_52_history_binding.protocol import sha, check, store


def indicators(code):
    return torch.tensor([int(c == code) for c in CELLS], dtype=torch.float64)


def contrasts(g):
    """All cube edges and higher factorial differences, from a FP64 Gram matrix."""
    def dot(a, b):
        return (a @ g @ b).item()

    def size(a):
        return dot(a, a)**0.5

    def ratio(a, b):
        return a/b if b else None

    edges, natural, interactions = {}, {}, {}
    delta = indicators('111') - indicators('000')
    for i, factor in enumerate('SPR'):
        for cell in CELLS:
            if cell[i] != '0':
                continue
            other = cell[:i] + '1' + cell[i+1:]
            step = indicators(other) - indicators(cell)
            edges[f'{factor}_{cell}'] = dict(l2=size(step),
                                            projection=ratio(dot(step, delta), dot(delta, delta)))
    for side in (0, 1):
        base = indicators(str(side)*3)
        direction = indicators(str(1-side)*3) - base
        for i, factor in enumerate('SPR'):
            key = list(str(side)*3)
            key[i] = str(1-side)
            step = indicators(''.join(key)) - base
            natural[f'{factor}{side}'] = dict(relative=ratio(size(step), size(base)),
                projection=ratio(dot(step, direction), dot(direction, direction)),
                cosine=ratio(dot(step, direction), size(step)*size(direction)))
    for group in ('SP','SR','PR','SPR'):
        w = torch.tensor([(-1)**sum(c['SPR'.index(f)] == '0' for f in group)
                          for c in CELLS], dtype=torch.float64) / 2**(3-len(group))
        interactions[group] = dict(l2=size(w), projection=ratio(dot(w,delta),dot(delta,delta)))
    return dict(natural=natural, edges=edges, interactions=interactions, natural_l2=size(delta))


def evaluate(folder, ready):
    from experiments.E4_66C_hy.capture import tensor_sha, DT
    done = json.loads((folder/'done.json').read_bytes())
    check((folder/'exit').read_text().strip() == '0' and
          sha(ready/'ready.json') == done['ready'] and len(done['records']) == 80, 'upstream')
    pairs = json.loads((ready/'ready.json').read_bytes())['pairs']
    results = []
    for j, pair in enumerate(pairs):
        records, states = {}, {}
        for key in ORDER:
            name = f'{j}_{key}'
            file = folder/(name+'.pt')
            meta = folder/(name+'.json')
            check(sha(meta) == done['records'][name], 'receipt')
            row = json.loads(meta.read_bytes())
            check(row['cell'] == key and row['pair'] == j and row['sha'] == sha(file)
                  and file.stat().st_size == row['bytes'], 'identity')
            t = torch.load(file, weights_only=True, map_location='cpu', mmap=True)
            check(set(t) == {15,33} and all(x.shape == (4,1560,2048) and x.dtype == DT
                  and torch.isfinite(x).all() and tensor_sha(x) == row['hashes'][str(b)]
                  for b,x in t.items()), 'state')
            records[key], states[key] = row, t
        for side in ('0','1'):
            ref = pair['sides'][int(side)]
            r = records['native'+side]
            check(r['hashes']['33'] == ref['tail'] and r['inputs'] == ref['visual']
                  and r['hashes'] == records[side*3]['hashes']
                  and r['inputs'] == records[side*3]['inputs'], 'reference drift')
        changed = records['000']['changes']
        check(all(r['changes'] == changed for r in records.values()), 'factor identity')
        changed['S'] = any(changed[k] for k in ('z0','cond','vision'))
        for i, f in enumerate('SPR'):
            for k in CELLS:
                alt = k[:i] + str(1-int(k[i])) + k[i+1:]
                check((records[k]['inputs'] != records[alt]['inputs']) == changed[f], 'factor swap')
        measures = {}
        for b in (15,33):
            g = torch.zeros((8,8), dtype=torch.float64)
            for n in (1,2,3,4):
                for chunk in range(0,1560,260):
                    x = torch.stack([states[k][b][-n,chunk:chunk+260] for k in CELLS])
                    x = x.flatten(1).double()
                    g += x @ x.T
                if n in (1,3,4):
                    measures[f'B{b}_{n}'] = contrasts(g)
        results.append(dict(group='train' if j < 4 else 'dev', frames=pair['frames'],
                            raw=pair['suffix'], pixels=pair['pixels_suffix'],
                            changed=changed, measures=measures))
        print('verified pair', j, flush=True)
    return dict(source=sha(folder/'done.json'), pairs=results)


if __name__ == '__main__':
    torch.set_num_threads(3)
    out, folder, ready = map(Path,sys.argv[1:])
    store(out/'summary.json', evaluate(folder, ready))
