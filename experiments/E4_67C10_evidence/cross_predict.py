"""Fixed E weights. Change probe granularity only. Hold the standby reservation through I/O."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_67C9_motion.extract import state
from experiments.E4_67C9_motion.physical import verify_input
from experiments.E4_67C9_motion.prepare import save, sha
from scripts.gpu_prepared import prepared
from wms.safemove import require
from .field import Field, MODES, nominations
from .field_fit import content, SEEDS, FULL
from .separability import records, read


def choices(prob, actions):
    """One full block or per-slot partial reads. Tie order is ascending flat index."""
    require(prob.shape == (34, 18720) and torch.isfinite(prob).all().item(), 'address scores')
    order = torch.argsort(prob.reshape(34, 12, -1), dim=-1, descending=True, stable=True)
    order += torch.arange(12, device=prob.device)[None, :, None]*1560
    choices = dict(block=prob.argmax(1, keepdim=True), one=order[:, :, :12].reshape(34, -1),
                   four=order[:, :, :3].reshape(34, -1))
    for a in choices.values():
        a[(actions == 0).all(-1)] = 0
    return {k: a.cpu().numpy().astype(np.int32) for k, a in choices.items()}


def stage(prep, full, field, parts):
    info = verify_input(prep)
    require(sha(full/'done.json') == FULL and int((field/'exit').read_text()) == 0, 'sources')
    seal = json.loads((field/'done.json').read_bytes())
    require(sha(field/'predictions.npz') == seal['predictions']
            and seal['prep'] == sha(prep/'done.json') and seal['full'] == FULL
            and seal['parts'] == [sha(p/'done.json') for p in parts], 'E provenance')
    with np.load(field/'predictions.npz') as f:
        control = dict(f)
    weights = {}
    for mode in MODES:
        for seed in SEEDS:
            name = f'{mode}_{seed}'
            path = field/(name+'.pt')
            require(sha(path) == seal['weights'][name], 'frozen '+name)
            w = torch.load(path, weights_only=True, map_location='cpu')
            net = Field(w['appearance.weight'].shape[1])
            net.load_state_dict(w, strict=True)
            weights[name] = net.eval()
    sources = json.loads((prep/'vision/index.json').read_bytes())
    m = json.loads((full/'done.json').read_bytes())
    require(m['input'] == info['vision'], 'capture')
    rows = records(parts)
    samples = []
    for j in range(231, 321):
        k = f'{j:03d}'
        v = prep/'vision'/(k+'.npz')
        require(sha(v) == sources[k], 'video')
        visual = state(full, k, m['records'][k], sources[k])
        with np.load(v) as data:
            visual['rgb'] = torch.from_numpy(data['rgb'])
        obs = read(rows[k], k, 'blind')
        geom = tuple(torch.from_numpy(obs[f]) for f in ('origin', 'direction', 'actions_m'))
        samples.append((visual, geom))
        if j % 10 == 0:
            print('host prep', j, flush=True)
    return samples, control, weights


def windows(samples, size):
    """Preserve the original index for every history in contiguous cache windows."""
    if size < 1:
        raise ValueError("window size")
    for first in range(0, len(samples), size):
        yield first, samples[first:first+size]


@torch.no_grad()
def main(out, prep, full, field, control, card, task, *parts):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'determinism')
    host, expected, weights = stage(prep, full, field, parts)
    payload = sum(x.numel()*x.element_size() for v, g in host for x in [*v.values(), *g])
    print('ready bytes', payload, flush=True)
    parts_host = list(windows(host, 10))
    largest = max(sum(x.numel()*x.element_size() for v, g in batch
                      for x in [*v.values(), *g]) for _, batch in parts_host)
    lease = prepared(control, card, task, 10240, 240)
    require(lease['free_bytes'] >= largest+8*2**30, 'GPU room for window and workspace')
    t = time.monotonic()
    lease.update(payload_bytes=payload, largest_window_bytes=largest, transfer_s=[])
    results = {}
    for first, batch in parts_host:
        t0 = time.monotonic()
        gpu = [({k: x.cuda() for k, x in v.items()}, tuple(x.cuda() for x in g)) for v, g in batch]
        lease['transfer_s'].append(time.monotonic()-t0)
        for name in expected:
            mode, seed = name.rsplit('_', 1)
            net = weights['H_'+seed if mode == 'replace' else name].cuda()
            use = 'shift_H' if mode == 'replace' else mode
            for j, (v, geom) in enumerate(gpu, start=first):
                logits = net(content(v, use), *geom, use)
                check = nominations(logits, geom[-1]).cpu().numpy()
                require(np.array_equal(check[:, 0], expected[name][j, :, 0])
                        and np.allclose(check[:, 1:], expected[name][j, :, 1:],
                                        atol=1e-8, rtol=1e-10), 'E readout changed')
                for key, value in choices(torch.sigmoid(logits), geom[-1]).items():
                    results.setdefault(name+'_'+key, []).append(value)
            print('replayed', first, name, round(time.monotonic()-t, 3),
                  torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)
        del gpu, v, geom, logits
    require(len(results) == 3*len(expected) and all(len(x) == 90 for x in results.values()),
            'every method must cover the full development split')
    save(out/'lease.json', lease)
    with (out/'addresses.npz').open('xb') as f:
        np.savez(f, **{k: np.stack(x) for k, x in results.items()})
    save(out/'done.json', dict(addresses=sha(out/'addresses.npz'), lease=sha(out/'lease.json'),
                              field=sha(field/'done.json'), parts=[sha(p/'done.json') for p in parts],
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    dest, prep, full, field, control, card, task, *parts = sys.argv[1:]
    main(Path(dest), Path(prep), Path(full), Path(field), Path(control), int(card), task,
         *map(Path, parts))
