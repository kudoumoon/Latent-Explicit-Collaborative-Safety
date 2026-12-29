"""C11-B4. Learn success of a verifiable foreground query, before actions."""
import json
import os
from pathlib import Path
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_67C10_evidence.write_fit import Writer, write_addresses
from scripts.gpu_prepared import prepared
from wms.safemove import require
from .intake import dump, digest
from .motion_votes import COUNT
from .value_fit import (admission, load_sample, transfer, records, registered, MARGIN,
                        PINS, _npz, TRAIN, MODES, SEEDS, STEPS)
from .value_writer import _visual


def labels(source, pin):
    require((source/'exit').read_text().strip() == '0' and digest(source/'done.json') == pin,
            'B3 seal')
    info = json.loads((source/'done.json').read_bytes())
    require(info['source'] == MARGIN and info['prep'] == PINS['prep1']
            and digest(source/'summary.json') == info['summary'], 'B3 parent')
    report = json.loads((source/'summary.json').read_bytes())
    r = report['support']['unique']
    require(2*r['supported_miss_scenes'] > r['miss_scenes'] > 0, 'B3 reachability')
    src = _npz(source/'labels.npz', info['labels'], ('foreground', 'eligible'))
    w, ok = src['foreground'], src['eligible']
    require(w.shape == ok.shape == (TRAIN, COUNT) and w.dtype == ok.dtype == np.bool_
            and not (w & ~ok).any() and 0 < w.sum() == report['foreground']
            and ok.sum() == report['eligible'], 'B3 labels')
    return w


def model(samples, y, mode, seed):
    require(len(samples) == len(y) and mode in MODES and seed in SEEDS, 'fit registration')
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    n = _visual(samples[0], mode).shape[-1]
    net = Writer(n).double().to(y.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    log = []
    for _ in range(STEPS):
        losses = []
        for j in generator.permutation(len(samples)):
            opt.zero_grad(set_to_none=True)
            sample = samples[j]
            score = net(_visual(sample, mode), sample[0], mode)
            loss = F.binary_cross_entropy_with_logits(score, y[j])
            require(torch.isfinite(loss).item(), 'nonfinite foreground loss')
            loss.backward()
            opt.step()
            losses.append(loss.item())
        log.append(losses)
    return net.eval(), log


@torch.no_grad()
def predict(net, sample, mode):
    x = net(_visual(sample, mode), sample[0], mode).cpu().numpy()
    require(x.shape == (COUNT,) and np.isfinite(x).all() and x.dtype == np.float64,
            'blind scores')
    return x


def main(out, control, card, task, source, pin, margin, prep, pilot, full, parts):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'determinism')
    foreground = labels(source, pin)
    part_sha = [registered(p, 'D', f'cx27part{i}') for i, p in enumerate(parts)]
    require(digest(margin/'done.json') == MARGIN and (margin/'exit').read_text().strip() == '0'
            and part_sha == json.loads((margin/'done.json').read_bytes())['parts'], 'ray registration')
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
    y = torch.from_numpy(foreground).double().cuda()
    nets, weights = {}, {}
    for seed in SEEDS:
        for mode in MODES:
            name = f'{mode}_{seed}'
            net, history = model(train, y, mode, seed)
            path = out/(name+'.pt')
            with path.open('xb') as f:
                torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f)
            weights[name] = dict(params=digest(path), log=dump(out/(name+'.json'), history))
            nets[name] = (net, mode)
            if mode == 'H':
                nets[f'replace_{seed}'] = (net, 'shift_H')
            print(name, 'mean', np.mean(history[-1]), 'peak', torch.cuda.max_memory_allocated(),
                  torch.cuda.max_memory_reserved(), time.monotonic(), flush=True)
    dev = {k: [] for k in nets}
    plans = {k: [] for k in nets}
    for i in range(321):
        sample = train[i] if i < TRAIN else transfer(samples[i-TRAIN])
        for name, (net, mode) in nets.items():
            q = predict(net, sample, mode)
            plans[name].append(write_addresses(q)['one'])
            if i >= TRAIN:
                dev[name].append(q)
    require(len(nets) == 14 and len(weights) == 12, 'models')
    for k, data in [('plans', plans), ('dev', dev)]:
        with (out/(k+'.npz')).open('xb') as f:
            np.savez(f, **{name: np.stack(v) for name, v in data.items()})
    dump(out/'done.json', dict(inputs=PINS, source=pin, parts=part_sha,
                               lease=digest(out/'lease.json'), plans=digest(out/'plans.npz'),
                               dev=digest(out/'dev.npz'), weights=weights, steps=STEPS, seeds=SEEDS,
                               train_bytes=volume, host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               peak_allocated=torch.cuda.max_memory_allocated(),
                               peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    out, ctl, card, task, source, pin, margin, prep, pilot, full, *parts = sys.argv[1:]
    main(Path(out), Path(ctl), int(card), task, Path(source), pin, Path(margin),
         Path(prep), Path(pilot), Path(full), list(map(Path, parts)))
