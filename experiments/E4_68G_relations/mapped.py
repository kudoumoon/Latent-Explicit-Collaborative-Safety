"""Run the locked G2 learner with four distinct maps per variant, strictly by outer fold."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .links import setup, inputs
from .learn import fit, prior, f

ARMS = {'learned': ('hy', 'early'), 'geolink': ('geo', 'early'), 'placed': ('hy', 'mass')}


def same_fold(path, seal, source, fold, device):
    file = path/f'{source}_{fold}.pt'
    f.check(f.sha(file) == seal['files'][file.name], 'map identity')
    payload = torch.load(file, weights_only=True, map_location='cpu')
    train, test = f.fold_ids(fold)
    f.check(payload['train'] == train.tolist() and payload['test'] == test.tolist(), 'crossed folds')
    i, w = payload['index'], payload['weight']
    f.check(i.shape == w.shape == (39, 5, f.N, 4) and torch.isfinite(w).all()
            and ((i == -1) == (w == 0)).all(), 'correspondence weights')
    return i.to(device), w.to(device)


def main(out, prep, target, capture, mapper, feedback):
    device = setup()
    info = inputs(prep, capture)
    start = time.monotonic()
    seal = json.loads((mapper/'done.json').read_bytes())
    f.check(f.sha(target) == '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333',
            'supervision edition')
    rep = feedback/'replies.npz'
    f.check(f.sha(rep) == 'b9ecdedd6447af9be123d4eb55e8d901ce2ded1e0a41ad30920585c17147008d',
            'physical reply edition')
    f.check(info['public'] == seal['public'] and f.sha(capture/'done.json') == seal['capture'],
            'features')
    with np.load(prep/'public.npz') as x:
        g = prior(x['z'], x['valid'], x['k'], x['action'])
        common = (*f.geometry(*f.arrays(x, device)), torch.as_tensor(g, dtype=torch.float32, device=device))
    bank = f.hidden(capture, info['index'], device)
    files, report = {}, {}
    for name, (source, mode) in ARMS.items():
        avg = {}
        maps = [same_fold(mapper, seal, source, fold, device) for fold in range(4)]
        for seed in f.SEEDS:
            pred, seen = {}, np.zeros(39)
            for fold, edges in enumerate(maps):
                test, rows, trace = fit(out, mode, seed, fold, (*common, *edges), bank, target, rep, device)
                # Preserve the actual learner mode in the checkpoint, and distinguish
                # the map externally by the artifact prefix and the pinned map hashes.
                old = out/f'{mode}_{seed}_{fold}.pt'
                new = out/f'{name}_{seed}_{fold}.pt'
                f.check(not new.exists(), 'artifact exists')
                old.rename(new)
                seen[test] += 1
                report[f'{name}_{seed}_{fold}'] = trace
                for key, x in rows.items():
                    if key in ('displaced','alternate','displaced_site','alternate_site'):
                        continue
                    if key not in pred:
                        pred[key] = np.empty((39, *x.shape[1:]), np.float32)
                    pred[key][test] = x
            f.check((seen == 1).all(), 'oof')
            f.write(out, f'{name}_{seed}', pred, files)
            for k, v in pred.items():
                if k not in avg:
                    avg[k] = v.astype(np.float64)
                else:
                    avg[k] += v
        f.write(out, name, {k: (v/len(f.SEEDS)).astype(np.float32) for k, v in avg.items()}, files)
        print('finished', name, time.monotonic()-start, flush=True)
    with (out/'training.json').open('x') as file:
        json.dump(report, file, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    for p in out.glob('*.pt'):
        files[p.name] = f.sha(p)
    result = dict(modes=list(ARMS), design=ARMS, seeds=f.SEEDS, epochs=f.EPOCHS, files=files,
                  seconds=time.monotonic()-start, public=info['public'], target=f.sha(target),
                  index=info['index'], capture=seal['capture'], transport=f.sha(mapper/'done.json'),
                  replies=f.sha(rep), peak=torch.cuda.max_memory_allocated(),
                  reserved=torch.cuda.max_memory_reserved())
    with (out/'done.json').open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
