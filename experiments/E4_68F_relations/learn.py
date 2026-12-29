"""Parent-blocked OOF development. Native tap capture, float32 readout, fixed steps."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from .model import MODES, TAPS, Relation, correction, geometry, objective

SEEDS = (6801, 6802, 6803)
EPOCHS = 10
N = 1560


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for piece in iter(lambda: f.read(2**20), b''):
            h.update(piece)
        return h.hexdigest()


def check(cond, message):
    if not cond:
        raise ValueError(message)


def arrays(data, device):
    return [torch.as_tensor(data[key], device=device, dtype=kind) for key, kind in zip(
        ('z', 'valid', 'pose', 'k', 'action'), (torch.float32, torch.bool, *([torch.float32]*3)))]


def fold_ids(fold):
    ids = np.arange(39)
    mask = ids//3 % 4 == fold
    return ids[~mask], ids[mask]


def supervision(path, train, device):
    """Construct train-only masks outside forward. The scorer joins predictions later."""
    rev = np.full(39, -1)
    rev[train] = np.arange(len(train))
    pos = np.zeros((len(train), 34, len(TAPS), N), bool)
    truth = np.full((len(train), 34, N), -1, np.int8)
    with np.load(path) as y:
        for key in ('source', 'static'):
            hh, d, t, p = y[key].T
            for j, tap in enumerate(TAPS):
                use = (rev[hh] >= 0) & (t == tap)
                pos[rev[hh[use]], d[use], j, p[use]] = True
        hh, d, t, p, label = y['future'].T
        check((t == 48).all(), 'aux time')
        use = rev[hh] >= 0
        truth[rev[hh[use]], d[use], p[use]] = label[use]
        risk = y['y'][train].astype(np.float32)
    return tuple(torch.as_tensor(x, device=device) for x in (risk, pos, truth))


def hidden(capture, index_pin, device):
    seal = json.loads((capture/'done.json').read_bytes())
    check(seal['input'] == index_pin and len(seal['records']) == 39, 'capture identity')
    bank = torch.empty(39, 5, N, 6144, device=device)
    for i in range(39):
        key = f'{i:03d}'
        meta, path = capture/(key+'.json'), capture/(key+'.pt')
        check(sha(meta) == seal['records'][key] and
              sha(path) == json.loads(meta.read_bytes())['sha'], 'capture content')
        raw = torch.load(path, weights_only=True, map_location='cpu')
        for layer, name in enumerate(('B9', 'B21', 'H')):
            h = raw[name]
            check(h.dtype == torch.bfloat16 and h.shape == (13, 30, 52, 2048), 'HY grid')
            flat = h[[t//4 for t in TAPS]].reshape(5, N, 2048).to(device, torch.float32)
            bank[i, :, :, layer*2048:(layer+1)*2048] = F.layer_norm(flat, (2048,))
        del raw
        if i % 5 == 0:
            print('read', i, flush=True)
    return bank


def fit(out, mode, seed, fold, observations, bank, target, device):
    torch.manual_seed(seed)
    train, test = fold_ids(fold)
    idx = torch.as_tensor(train, device=device)
    labels = supervision(target, train, device)
    net = Relation(mode).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    groups = train.reshape(-1, 3)
    rng = np.random.default_rng(seed+fold)
    trace = []
    for epoch in range(EPOCHS):
        terms = []
        for batch in np.array_split(rng.permutation(len(groups)), 3):
            local = torch.as_tensor((batch[:, None]*3+np.arange(3)).ravel(), device=device)
            ids = idx[local]
            inputs = tuple(x.index_select(0, ids) for x in observations)
            y = tuple(a.index_select(0, local) for a in labels)
            h = None if bank is None else bank.index_select(0, ids)
            outputs = net(h, inputs)
            loss, parts = objective(outputs, y, mode not in ('signed', 'sweep_noaux'))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            terms.append(parts)
            del h, inputs, outputs, loss
        trace.append(torch.stack(terms).mean(0).tolist())
    prefix = f'{mode}_{seed}_{fold}'
    with (out/(prefix+'.pt')).open('xb') as f:
        torch.save(dict(state=net.state_dict(), seed=seed, mode=mode, fold=fold,
                        train=train.tolist(), test=test.tolist(), losses=trace), f)
    net.eval()
    with torch.no_grad():
        ids = torch.as_tensor(test, device=device)
        h = None if bank is None else bank.index_select(0, ids)
        obs = tuple(x.index_select(0, ids) for x in observations)
        r, s, p = net(h, obs)
        values = dict(risk=r.sigmoid(), site=s.view(-1, 34, 5, 30, 52),
                      point=p.view(-1, 34, 30, 52))
        if mode in ('anchor', 'sensor'):
            delta = correction(p, obs[2])
            values['without'] = (r-delta).sigmoid()
            values['mean_action'] = (r-delta+delta.mean(1, keepdim=True)).sigmoid()
            values['mean_history'] = (r-delta+delta.view(-1, 3, 34).mean(
                1, keepdim=True).expand(-1, 3, -1).reshape_as(delta)).sigmoid()
        if mode == 'future':
            # Geometry and all weights held fixed. Change ONLY the incoming H.
            shifts = [h.roll(780, 2), h.view(-1, 3, *h.shape[1:]).roll(1, 1).reshape_as(h)]
            for label, swap in zip(('displaced', 'alternate'), shifts):
                z, a, _ = net(swap, obs)
                values[label] = z.sigmoid()
                values[label+'_site'] = a.view(-1, 34, 5, 30, 52)
    print(prefix, 'BCE,act,hist,src,point', [round(v, 5) for v in trace[-1]], flush=True)
    return test, {k: v.cpu().numpy() for k, v in values.items()}, trace


def write(out, name, values, files):
    check(all(np.isfinite(v).all() for v in values.values()), 'nonfinite')
    dest = out/(name+'.npz')
    with dest.open('xb') as f:
        np.savez(f, **values)
    files[dest.name] = sha(dest)


def main(out, prepared, target, capture, modes):
    device = torch.device('cuda')
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    check(torch.cuda.device_count() == 1 and all(m in MODES for m in modes), 'task')
    info = json.loads((prepared/'done.json').read_bytes())
    check(sha(prepared/'public.npz') == info['public'], 'numerical observations')
    check((capture == '-') == all(m in ('depth', 'current', 'sensor', 'sweep_depth') for m in modes), 'mode')
    check(sha(target) == '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333',
          'supervision edition')
    t0 = time.monotonic()
    bank = None if capture == '-' else hidden(Path(capture), info['index'], device)
    files, report = {}, {}
    with np.load(prepared/'public.npz') as data:
        raw = arrays(data, device)
    for mode in modes:
        observations = geometry(*raw, current=mode == 'current')
        if mode.startswith('sweep'):
            from .closest import geometry as minimum
            with np.load(prepared/'public.npz') as data:
                prior = minimum(data['z'], data['valid'], data['k'], data['action'])
            observations += (torch.as_tensor(prior, device=device, dtype=torch.float32),)
        avg = {}
        for seed in SEEDS:
            pred = {}
            seen = np.zeros(39)
            for f in range(4):
                test, rows, trace = fit(out, mode, seed, f, observations, bank, target, device)
                seen[test] += 1
                report[f'{mode}_{seed}_{f}'] = trace
                for key, x in rows.items():
                    if key not in pred:
                        pred[key] = np.empty((39, *x.shape[1:]), np.float32)
                    pred[key][test] = x
            check((seen == 1).all(), 'oof')
            write(out, f'{mode}_{seed}', pred, files)
            for k, v in pred.items():
                if k not in avg:
                    avg[k] = v.astype(np.float64)
                else:
                    avg[k] += v
        write(out, mode, {k: (v / len(SEEDS)).astype(np.float32) for k, v in avg.items()}, files)
        del observations, avg, pred
    (out/'training.json').write_text(json.dumps(report, allow_nan=False))
    files['training.json'] = sha(out/'training.json')
    for p in out.glob('*.pt'):
        files[p.name] = sha(p)
    seal = dict(modes=modes, seeds=SEEDS, epochs=EPOCHS, files=files, seconds=time.monotonic()-t0,
                public=info['public'], target=sha(target), index=info['index'],
                capture=None if bank is None else sha(Path(capture)/'done.json'),
                peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    (out/'done.json').write_text(json.dumps(seal, indent=2))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4], sys.argv[5:])
