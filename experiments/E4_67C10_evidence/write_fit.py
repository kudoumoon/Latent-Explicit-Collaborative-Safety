"""Train a once-per-history write, prior to the arrival of any candidate trajectories."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.E4_67C9_motion.prepare import save, sha
from scripts.gpu_prepared import prepared
from wms.safemove import require
from .field import Field, MODES, WIDTH
from .field_fit import content, feed, STEPS, SEEDS, PILOT, FULL
from .separability import records, read
from .sparse import CELLS, SLOTS


GRIDS = {'block': 1, 'one': 144, 'four': 36}


def write_addresses(scores):
    """Single top block or dense temporal coverage, stable ascending ties."""
    require(scores.shape == (SLOTS*CELLS,) and np.isfinite(scores).all(), 'write scores')
    order = np.argsort(-scores.reshape(SLOTS, CELLS), axis=1, kind='stable')
    order += np.arange(SLOTS)[:, None]*CELLS
    return dict(block=np.array([scores.argmax()], dtype=np.int32),
                one=order[:, :12].ravel().astype(np.int32),
                four=order[:, :3].ravel().astype(np.int32))


def target(mask, actions):
    move = (actions != 0).any(1)
    require(mask.shape == (34, SLOTS*CELLS) and mask.dtype == torch.bool
            and move.sum().item() == 33 and not mask[~move].any(), 'training bank')
    return mask[move].double().mean(0)


def camera(origin, direction):
    """Optical features in a fixed frame. Neither direction nor length from a candidate."""
    x, y, z = origin.reshape(-1, 3).T
    a, b, c = direction.reshape(-1, 3).T
    t = torch.linspace(-1., -1/12, SLOTS, device=x.device, dtype=x.dtype).repeat_interleave(CELLS)
    return torch.stack((z, x, y, c, a, b, t, a.abs(), b.abs(), c*x-a*z, (c*x-a*z).abs()), -1)


class Writer(Field):
    def __init__(self, channels):
        super().__init__(channels)
        self.joint[-1] = nn.Linear(WIDTH, 1)
        nn.init.constant_(self.joint[-1].bias, -7.)

    def forward(self, visual, rays, mode):
        return self.joint(F.silu(self.ray(rays)+self.encode(visual, mode))).squeeze(-1)


def prepare(samples, parts):
    require(len(samples) == 321 and len(parts) == 3, 'input population')
    rows = records(parts)
    total = {k: np.zeros(SLOTS*CELLS, dtype=np.int64) for k in GRIDS}
    inputs = []
    for i, ((origin, direction, actions), packet, mask) in enumerate(samples):
        q = None
        if i < 231:
            q = target(mask, actions)
            key = f'{i:03d}'
            labels = read(rows[key], key, 'targets')
            for k in GRIDS:
                x = labels['count' if k == 'block' else k].reshape(34, -1)
                require(not x[(actions == 0).all(1).numpy()].any(), 'stop support')
                total[k] += (x > 0).sum(0)
        else:
            require(mask is None, 'unexpected supervision')
        inputs.append((camera(origin, direction), packet, q))
    prior = {'prior_'+k: np.tile(write_addresses(v)[k], (90, 1)) for k, v in total.items()}
    return inputs, prior


def fit(out, samples, mode, seed):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    n = content(samples[0][1], mode).shape[-1]
    net = Writer(n).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    stem = f'{mode}_{seed}'
    log = []
    t = time.monotonic()
    for epoch in range(STEPS):
        losses = []
        for j in generator.permutation(231):
            rays, packet, y = samples[j]
            opt.zero_grad(set_to_none=True)
            scores = net(content(packet, mode), rays.cuda(), mode)
            loss = F.binary_cross_entropy_with_logits(scores, y.cuda())
            require(torch.isfinite(loss).item(), 'nonfinite loss')
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        log.append(losses)
        print(stem, epoch, np.mean(losses), time.monotonic()-t,
              torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)
    save(out/(stem+'.json'), log)
    path = out/(stem+'.pt')
    with path.open('xb') as f:
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f)
    outputs = {}
    with torch.no_grad():
        net.eval()
        for rays, packet, y in samples[231:]:
            require(y is None, 'development')
            visual = content(packet, mode)
            for key, how in ([(stem, mode), (f'replace_{seed}', 'shift_H')]
                             if mode == 'H' else [(stem, mode)]):
                q = net(visual, rays.cuda(), how).cpu().numpy()
                for grid, pick in write_addresses(q).items():
                    outputs.setdefault(key+'_'+grid, []).append(pick)
    return {k: np.stack(v) for k, v in outputs.items()}, sha(path)


def main(out, control, card, task, prep, pilot, full, *parts):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'determinism')
    lease = prepared(control, card, task, 8192, 1100)
    # A native CUDA allocator segment for the FP64 intermediates. Reuse the same
    # allocator and stream across the full run. The first, light ray fit alone
    # never exercises the larger RGB/H workspace.
    workspace = torch.empty(4*2**30, device='cuda', dtype=torch.uint8)
    del workspace
    lease['workspace_cached'] = torch.cuda.memory_reserved()
    save(out/'lease.json', lease)
    require(lease['workspace_cached'] >= 4*2**30, 'workspace was not cached')
    torch.cuda.reset_peak_memory_stats()
    print('workspace', lease['workspace_cached'], flush=True)
    with ThreadPoolExecutor(max_workers=6) as workers:
        samples, outputs = prepare(feed(prep, pilot, full, parts, ordered_map=workers.map), parts)
    require(torch.cuda.memory_reserved() >= 4*2**30, 'lost workspace')
    weights = {}
    for seed in SEEDS:
        for mode in MODES:
            new, digest = fit(out, samples, mode, seed)
            require(not set(new).intersection(outputs), 'duplicate readout')
            outputs.update(new)
            weights[f'{mode}_{seed}'] = digest
    require(len(outputs) == 45 and all(x.shape == (90, GRIDS[k.rsplit('_', 1)[1]])
                                       for k, x in outputs.items()), 'method count')
    with (out/'addresses.npz').open('xb') as f:
        np.savez_compressed(f, **outputs)
    save(out/'done.json', dict(addresses=sha(out/'addresses.npz'), lease=sha(out/'lease.json'),
                              weights=weights, seeds=SEEDS, steps=STEPS, prep=sha(prep/'done.json'),
                              pilot=PILOT, full=FULL, parts=[sha(p/'done.json') for p in parts],
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    dest, ctl, card, task, *upstream = sys.argv[1:]
    main(Path(dest), Path(ctl), int(card), task, *map(Path, upstream))
