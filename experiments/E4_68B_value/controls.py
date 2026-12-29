"""Post-audit controls for the split arm. Same objectives, layout folds and widths."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68A_relation import sensors
from wms.safemove import require
from . import learn as l

MODES = ('pixels', 'wrong', 'geometry')


def reader(mode, dim):
    require(mode in MODES, 'split control')
    model = l.Reader('split', dim)
    if mode == 'geometry':
        model.mode = 'geometry_only'
    return model.double()


def restore(path, device='cpu'):
    state = torch.load(path, weights_only=True, map_location=device)
    model = reader(state['mode'], state['dim'])
    model.load_state_dict(state['model'])
    return model.to(device).eval(), state['stats']


def run(out, base, cache, seg, labels, *modes):
    require(torch.cuda.device_count() == 1 and set(modes) <= set(MODES)
            and len(set(modes)) == len(modes) > 0, 'sensor job')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    h, g, ids = l.observations(base, cache)
    x = l.a.physical(seg, ids)
    y = l.supplemental(labels, ids)
    g = g.cuda()
    targets = tuple(torch.as_tensor(v, device='cuda').reshape(336, *v.shape[2:]) for v in
                    (x['refuted'], x['counts'] > 0, y['truth'] == 'PENETRATION', y['base'] == 'PASS'))
    folds = np.repeat(l.a.s.chosen.old.FOLD, 2)
    files, traces = {}, {}
    for mode in modes:
        raw = h if mode == 'geometry' else sensors.source(base, h, ids, mode)
        dim = raw.shape[-1]
        for seed in l.a.SEEDS:
            name = mode+str(seed)
            pred = {}
            for k in range(6):
                train, test = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
                require(len(train) == 280 and len(test) == 56, 'complete history fold')
                torch.manual_seed(seed)
                model = reader(mode, dim).cuda()
                torch.cuda.reset_peak_memory_stats()
                a = raw[train].to(device='cuda', dtype=torch.double)
                state = l.a.stats(a, g[train])
                data = l.a.normalize(a, g[train], state)
                del a
                trace = l.optimize(model, (*data, *(v[train] for v in targets)), seed)
                del data
                path = out/f'{name}_{k}.pt'
                with path.open('xb') as f:
                    torch.save(dict(mode=mode, dim=dim, seed=seed, fold=k, epochs=l.a.EPOCHS,
                                    stats=state, model=model.state_dict()), f)
                cp, state = restore(path, 'cuda')
                require(all(torch.equal(x, y) for x, y in zip(model.parameters(), cp.parameters())),
                        'reload')
                batch = l.a.normalize(raw[test].to(device='cuda', dtype=torch.double), g[test], state)
                for var, t in l.forecast(cp, *batch).items():
                    if var not in pred:
                        pred[var] = np.full((336, *t.shape[1:]), np.nan)
                    pred[var][test] = t.cpu().numpy()
                del batch
                traces[path.name] = dict(
                    held=(test[::2]//2).tolist(), weights=digest(path), losses=trace,
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),
                    parameters=sum(p.numel() for p in cp.parameters()))
                print(name, k, round(time.monotonic()-start, 1), flush=True)
            require(all(np.isfinite(v).all() for v in pred.values()), 'missing scores')
            key = name+'.npz'
            files[key] = l.replay.d.seal(out/key, pred)
    print('sealed', dump(out/'done.json', dict(
        script=digest(__file__), sensor=digest(sensors.__file__), model=digest(l.__file__),
        capture=l.prior(base, 'a68capture3')[1], cache=l.a.s.CACHE, seg=l.a.SEG, labels=l.replay.m.PIN,
        modes=modes, seeds=l.a.SEEDS, epochs=l.a.EPOCHS, files=files,
        training=dump(out/'training.json', traces))), flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:6]), *sys.argv[6:])
