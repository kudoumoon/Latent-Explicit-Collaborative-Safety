"""Only training witness maps. Score each held history independently of other histories."""
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.E4_67C9_motion.prepare import save, sha
from experiments.E4_67C9_motion.extract import state
from experiments.E4_67C9_motion.physical import verify_input
from wms.safemove import require

from .field import Field, MODES, nominations, normalize, rgb_visual
from .separability import records, read

STEPS = 5
SEEDS = (1051, 2027)
PILOT = '904597ceea6fcac455df9991dd4e19ab83c8f9f8aa877d65ab31fb695177f104'
FULL = '654f748f2a635a0f50c06981a030e89394786f88635c5c4542c2f07d1395b0f7'


def feed(prep, pilot, full, parts, ordered_map=map):
    info = verify_input(prep)
    require(sha(pilot/'done.json') == PILOT and sha(full/'done.json') == FULL, 'capture pins')
    source = json.loads((prep/'vision/index.json').read_bytes())
    capture = json.loads((full/'done.json').read_bytes())
    require(capture['input'] == info['vision'], 'capture origin')
    pilot_record = json.loads((pilot/'done.json').read_bytes())['records']
    with open('docs/goal/E4_67C10/D/runs.csv') as f:
        expected = {x['task']: x['evidence_sha256'] for x in csv.DictReader(f)}
    for i, part in enumerate(parts):
        require(sha(part/'done.json') == expected[f'cx27part{i}'], 'C10-D pin')
    rows = records(parts)
    def load_one(key):
        f = prep/'vision'/(key+'.npz')
        require(sha(f) == source[key], 'RGB source')
        with np.load(f) as raw:
            rgb = torch.from_numpy(raw['rgb'])
        require(rgb.dtype == torch.uint8 and rgb.shape == (49, 360, 624, 3), 'images')
        visual = state(pilot, key, pilot_record[key], source[key]) if key == '000' else state(
            full, key, capture['records'][key], source[key])
        require(all(v.dtype == torch.bfloat16 and torch.isfinite(v).all()
                    for v in visual.values()), 'native capture')
        view = read(rows[key], key, 'blind')
        require(np.array_equal(view['ticks'], np.arange(0, 48, 4)), 'address clock')
        geom = tuple(torch.from_numpy(view[name]) for name in ('origin', 'direction', 'actions_m'))
        target = None
        if int(key) < 231:
            truth = read(rows[key], key, 'targets')['count'].reshape(34, -1) > 0
            target = torch.from_numpy(truth)
        return geom, dict(visual, rgb=rgb), target

    samples = []
    for i, item in enumerate(ordered_map(load_one, sorted(rows))):
        samples.append(item)
        if i % 20 == 0:
            print('input', i, flush=True)
    return samples


def content(record, mode):
    if mode == 'ray':
        return torch.zeros((13, 30, 52, 1), dtype=torch.float64, device='cuda')
    if mode == 'rgb':
        return normalize(rgb_visual(record['rgb'].cuda()))
    x = record['Z' if mode == 'Z' else 'H'].cuda()
    return normalize(x)


def fit(out, samples, mode, seed):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    n = content(samples[0][1], mode).shape[-1]
    net = Field(n).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    log = []
    stem = f'{mode}_{seed}'
    stamp = time.monotonic()
    for epoch in range(STEPS):
        net.train()
        losses = []
        for j in generator.permutation(231):
            state_in, x, target = samples[j]
            o, r, a = [v.cuda() for v in state_in]
            move = (a != 0).any(1)
            opt.zero_grad(set_to_none=True)
            raw = net(content(x, mode), o, r, a[move], mode)
            y = target.cuda()[move].double()
            require(raw.shape == y.shape == (33, 18720), 'fields')
            loss = F.binary_cross_entropy_with_logits(raw, y)
            require(torch.isfinite(loss).item(), 'nonfinite training')
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        log.append(losses)
        print(stem, epoch, np.mean(losses), time.monotonic()-stamp,
              torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)
    net.eval()
    path = out/(stem+'.pt')
    with path.open('xb') as handle:
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, handle)
    save(out/(stem+'.json'), log)
    picks, swap = [], []
    with torch.no_grad():
        for j, (state_in, x, target) in enumerate(samples[231:]):
            require(target is None, 'unexpected supervision')
            o, r, a = [v.cuda() for v in state_in]
            visual = content(x, mode)
            q = net(visual, o, r, a, mode)
            if j == 0:
                reverse = net(visual, o, r, a.flip(0), mode).flip(0)
                single = net(visual, o, r, a[:1], mode)
                require(torch.allclose(q, reverse, atol=1e-9, rtol=0) and
                        torch.allclose(q[:1], single, atol=1e-9, rtol=0), 'candidate leakage')
            require(torch.isfinite(q).all().item(), 'nonfinite inference')
            picks.append(nominations(q, a).cpu().numpy())
            if mode == 'H':
                other = net(visual, o, r, a, 'shift_H')
                require(torch.isfinite(other).all().item(), 'swap')
                swap.append(nominations(other, a).cpu().numpy())
    return np.stack(picks), np.stack(swap) if swap else None, sha(path)


def main(out, prep, pilot, full, *parts):
    require(torch.cuda.device_count() == 1 and os.environ.get('CUBLAS_WORKSPACE_CONFIG')
            == ':4096:8', 'require one leased device and deterministic settings')
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('GPU', torch.cuda.get_device_name(), torch.cuda.mem_get_info(), flush=True)
    samples = feed(prep, pilot, full, parts)
    outputs, weights, separate = {}, {}, {}
    for seed in SEEDS:
        for mode in MODES:
            stem = f'{mode}_{seed}'
            outputs[stem], alt, weights[stem] = fit(out, samples, mode, seed)
            if alt is not None:
                outputs['replace_'+str(seed)] = alt
            file = out/(stem+'_nominations.npz')
            with file.open('xb') as f:
                np.savez(f, picks=outputs[stem], **({'alt': alt} if alt is not None else {}))
            separate[stem] = sha(file)
    with (out/'predictions.npz').open('xb') as f:
        np.savez(f, **outputs)
    save(out/'done.json', dict(predictions=sha(out/'predictions.npz'), names=list(outputs),
                              weights=weights, checkpoints=separate, steps=STEPS, seeds=SEEDS,
                              prep=sha(prep/'done.json'), pilot=PILOT, full=FULL,
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved(),
                              parts=[sha(p/'done.json') for p in parts]))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
