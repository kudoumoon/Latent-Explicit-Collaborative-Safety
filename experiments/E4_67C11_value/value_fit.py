"""C11-B2 GPU fit. No depth access, action inputs, or development outcomes."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

from experiments.E4_67C10_evidence.separability import records, read
from experiments.E4_67C10_evidence.specificity import registered
from experiments.E4_67C10_evidence.write_fit import camera
from scripts.gpu_prepared import prepared
from wms.safemove import require
from .intake import digest, dump
from .physical_value import fixed, choose
from .ray_extract import admission, _npz, _state, PINS, CAL
from .value_writer import targets, fit, predict, MODES, SEEDS, STEPS, TRAIN

MARGIN = 'bfbc61bb02d4b0a8b74905f5a7ed5c5db09e8a7f869bd3f82f2cf2f2e68ab4a8'


def labels(source):
    require(digest(source/'done.json') == MARGIN and (source/'exit').read_text().strip() == '0',
            'train utility receipt')
    meta = json.loads((source/'done.json').read_bytes())
    require(meta['prep'] == PINS['prep1'] and digest(source/'summary.json') == meta['summary'],
            'B1 origin')
    status = json.loads((source/'summary.json').read_bytes())
    require(status['sweep']['some_sweep']['gain_scenes'] >= 31 and
            status['marginal']['sum']['scenes_above_1e_12'] >= 31, 'no value variation')
    x = _npz(source/'target.npz', meta['targets'], ('values', 'allowed', 'base'))
    require(np.array_equal(x['base'], fixed()), 'reference memory')
    return targets(x['values'], x['allowed'])


def load_sample(job, row):
    v = _npz(job.prep/'vision'/(job.key+'.npz'), job.vision, (*CAL, 'rgb'))
    packet = _state(job, v['K_rgb'])
    require(all(torch.isfinite(x).all() for x in packet.values()), 'nonfinite features')
    require(v['rgb'].shape == (49, 360, 624, 3) and v['rgb'].dtype == np.uint8, 'RGB')
    packet['rgb'] = torch.from_numpy(v['rgb'])
    # The authenticated C10 container also holds plans. Do not decode them.
    source = row[0]/'blind'/(job.key+'.npz')
    require(digest(source) == row[1], 'ray ledger')
    with np.load(source, allow_pickle=False) as f:
        require(np.array_equal(f['ticks'], np.arange(0, 48, 4)), 'index time')
        rays = camera(torch.from_numpy(f['origin']), torch.from_numpy(f['direction']))
    require(rays.dtype == torch.float64 and rays.shape == (18720, 11) and
            torch.isfinite(rays).all().item(), 'camera features')
    return rays, packet


def transfer(sample):
    rays, packet = sample
    return rays.cuda(), {k: t.cuda() for k, t in packet.items()}


def fit_all(out, train, y):
    weights, nets = {}, {}
    for seed in SEEDS:
        for mode in MODES:
            net, history = fit(train, y, mode, seed)
            name = f'{mode}_{seed}'
            path = out/(name+'.pt')
            with path.open('xb') as f:
                torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f)
            weights[name] = dict(params=digest(path), log=dump(out/(name+'.json'), history))
            nets[name] = (net, mode)
            if mode == 'H':
                nets[f'replace_{seed}'] = (net, 'shift_H')
            print(name, 'mean', np.mean(history[-1]), 'peak', torch.cuda.max_memory_allocated(),
                  torch.cuda.max_memory_reserved(), time.monotonic(), flush=True)
    return weights, nets


def main(out, control, card, task, source, prep, pilot, full, parts):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'determinism')
    y, scale = labels(source)
    part_sha = [registered(p, 'D', f'cx27part{i}') for i, p in enumerate(parts)]
    require(part_sha == json.loads((source/'done.json').read_bytes())['parts'], 'B1 rays')
    rows = records(parts)
    _, jobs = admission(prep, pilot, full)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = []
        for i, item in enumerate(pool.map(lambda j: load_sample(j, rows[j.key]), jobs)):
            samples.append(item)
            if i % 10 == 0:
                print('input', i, time.monotonic()-start, flush=True)
    require(len(samples) == 321, 'visual population')
    volume = sum(t.numel()*t.element_size() for r, v in samples[:TRAIN] for t in (r, *v.values()))
    require(volume < 28*2**30, 'payload budget')
    print('host ready', volume, 'bytes', time.monotonic()-start, flush=True)
    lease = prepared(control, card, task, 36*1024, 1500)
    dump(out/'lease.json', lease)
    torch.cuda.reset_peak_memory_stats()
    train = [transfer(x) for x in samples[:TRAIN]]
    del samples[:TRAIN]
    weights, nets = fit_all(out, train, torch.from_numpy(y).cuda())
    prior = y.mean(0)
    plans = {k: [] for k in [*nets, 'prior', 'fixed']}
    dev = {k: [] for k in nets}
    for i in range(321):
        sample = train[i] if i < TRAIN else transfer(samples[i-TRAIN])
        for name, (net, mode) in nets.items():
            q = predict(net, sample, mode)
            plans[name].append(choose(q))
            if i >= TRAIN:
                dev[name].append(q)
        plans['prior'].append(choose(prior))
        plans['fixed'].append(fixed())
    require(len(nets) == 14 and len(weights) == 12, 'models')
    for key, data in [('plans', plans), ('dev', dev)]:
        with (out/(key+'.npz')).open('xb') as f:
            np.savez(f, **{k: np.stack(v) for k, v in data.items()})
    dump(out/'done.json', dict(inputs=PINS, margin=MARGIN, scale=scale, parts=part_sha,
                               lease=digest(out/'lease.json'), plans=digest(out/'plans.npz'),
                               dev=digest(out/'dev.npz'), weights=weights, steps=STEPS, seeds=SEEDS,
                               train_bytes=volume, host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               peak_allocated=torch.cuda.max_memory_allocated(),
                               peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    out, ctl, card, task, source, prep, pilot, full, *parts = sys.argv[1:]
    main(Path(out), Path(ctl), int(card), task, Path(source), Path(prep), Path(pilot),
         Path(full), list(map(Path, parts)))
