"""H3. Train the next observable return, never the hidden first-ticket label as input."""
import json
from pathlib import Path
import sys
import time

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

from . import events as e
from .ledger import f, purchases, public_geometry, SourceModel
from experiments.E4_68G_relations.surface import closest
from experiments.E4_68G_relations.surface_reply import addresses

VARIANTS = ('independent', 'before', 'reply', 'depth')
TARGET = e.TARGET


class Complement(nn.Module):
    """One score per ordered source pair and action. No pooled outcome labels."""
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(2*width, 24), nn.SiLU())
        self.joint = nn.Sequential(nn.Linear(3*24+10, 24), nn.SiLU(), nn.Linear(24, 1))
        self.single = nn.Linear(24, 1)

    def forward(self, x, index, first, mode):
        z = self.embed(x.flatten(-2))
        if mode == 'independent':
            return self.single(z).squeeze(-1)
        # [history, candidate, purchased first, possible second, channels]
        a = z[:, :, index, None, :].expand(-1, -1, -1, 4, -1)
        b = z[:, :, None, :, :].expand_as(a)
        measured = first[:, :, :, None, :].expand(-1, -1, -1, 4, -1)
        if mode == 'before':
            measured = torch.zeros_like(measured)
        features = torch.cat((a, b, b-a, measured), -1)
        return self.joint(features).squeeze(-1)


def receipts(book, rows, index, device):
    # The caller must explicitly supply purchased indices. No sync or order inputs.
    fields = ('hit', 'refute', 'unknown', 'fresh_old', 'drop')
    values = []
    for k in fields:
        val = book[k][rows[:, None], :, np.asarray(index)[None, :]].swapaxes(1, 2)
        values.append(val.any(-1) if k == 'drop' else val)
    return torch.as_tensor(np.concatenate(values, -1), dtype=torch.float32, device=device)


def complement(proxy):
    return ~proxy[..., :, None] & proxy[..., None, :]


def train(x, first, proxy, mode, seed):
    torch.manual_seed(seed)
    model = Complement(x.size(-1)).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
    truth = proxy if mode == 'independent' else complement(proxy)
    valid = ~torch.eye(4, device=x.device, dtype=torch.bool)
    trace = []
    for _ in range(e.STEPS):
        opt.zero_grad(set_to_none=True)
        logits = model(x, [0, 1, 2, 3], first, mode)
        values = F.binary_cross_entropy_with_logits(logits, truth.float(), reduction='none')
        cost = values.mean() if mode == 'independent' else values[..., valid].mean()
        cost.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        trace.append(cost.detach())
    return model.eval(), torch.stack(trace).tolist()


@torch.no_grad()
def design(obs, trained, encoder, seed, test, geo, address):
    # Only the evaluated H1 rows of this exact parent-fold are used for inference.
    with np.load(trained/f'blind_{encoder}_{seed}.npz') as saved:
        states = torch.as_tensor(saved['state'][test], device=obs.g.device)
        motion = torch.as_tensor(saved['motion'][test], device=obs.g.device)
    ids = torch.as_tensor(address[test], device=obs.g.device)
    where = torch.arange(len(ids), device=obs.g.device)[:, None]
    local = obs.subset(test)
    a = local.center[where, ids][:, None]
    b = a + motion[where, ids, 0][:, None] - .5*local.actions[:, :, None]
    c = a + motion[where, ids, 1][:, None] - local.actions[:, :, None]
    d = torch.stack((closest(a, b), closest(b, c)), -1)
    return e.represent(geo[test], local.g, states[where, ids], d, 'relation')


def independent(p):
    return (1.-p[:, :, :1])*p[:, :, 1:]


@torch.no_grad()
def submit(out, trained, events, meta, obs, prep, tiles, addresses_, device, files):
    for policy, ids in addresses_.items():
        if policy not in ('geometry', 'point'):
            continue
        book = purchases(tiles, policy)
        f.check(np.array_equal(book['ids'], ids), 'address truth')
        with np.load(prep/'public.npz') as data:
            geo = torch.as_tensor(public_geometry(data, ids)[0], device=device)
        result = {}
        for seed in f.SEEDS:
            for fold in range(4):
                test = f.fold_ids(fold)[1]
                paid = receipts(book, test, [0], device)
                rep = {k: design(obs, trained, k, seed, test, geo, ids)
                       for k in ('surface', 'depth')}
                x = rep['surface']
                def fill(key, tensor):
                    item = tensor.cpu().numpy()
                    if key not in result:
                        result[key] = np.full((39, *item.shape[1:]), np.nan, dtype=np.float32)
                    result[key][test] = item
                for mode in VARIANTS:
                    factory = lambda _: Complement(x.size(-1))
                    model, _ = e.checkpoint(out, dict(files=files), f'{mode}_{seed}', seed,
                                            mode, fold, device, factory)
                    inp = rep['depth'] if mode == 'depth' else x
                    p = model(inp, [0], paid, mode).sigmoid()
                    gain = independent(p) if mode == 'independent' else p[:, :, 0, 1:]
                    fill(f'{mode}_{seed}', gain)
                    if mode == 'reply':
                        shifted = model(x, [0], paid.roll(1, 1), mode)
                        fill(f'wrong_{seed}', shifted.sigmoid()[:, :, 0, 1:])
                        empty = model(x, [0], torch.zeros_like(paid), mode)
                        fill(f'empty_{seed}', empty.sigmoid()[:, :, 0, 1:])
                net, _ = e.checkpoint(events, meta, f'relation_{seed}', seed, 'relation', fold,
                                      device, lambda _: SourceModel(x.size(-1)))
                scores, expect = net(x)
                fill(f'scores_{seed}', scores)
                sync = expect[..., 4].sigmoid().mean(-1)
                fill(f'sync_{seed}', sync)
                if policy == 'geometry':
                    with np.load(events/f'relation_{seed}.npz') as saved:
                        for k, value in [('scores', scores), ('forecast', expect.sigmoid())]:
                            f.check(np.allclose(saved[k][test], value.cpu().numpy(),
                                                atol=1.e-5, rtol=0.), 'H2 inference replay')
        for mode in (*VARIANTS, 'wrong', 'empty', 'sync'):
            p = np.mean([result[f'{mode}_{s}'] for s in f.SEEDS], axis=0, dtype=float)
            if mode == 'sync':
                p = np.mean([independent(result[f'sync_{s}'].astype(float))
                             for s in f.SEEDS], axis=0)
            result[mode] = 1+np.sort(p, axis=1).sum(1).argmax(1)
        f.write(out, policy, result, files)


def main(out, prep, capture, target, mapper, trained, tiles, events, tickets):
    device = e.setup()
    start = time.monotonic()
    f.check(f.sha(target) == TARGET and f.sha(mapper/'done.json') == e.MAPPER, 'H1 inputs')
    info, lock = e.inputs(prep, capture), e.audit(trained)
    align = json.loads((mapper/'done.json').read_bytes())
    meta = json.loads((events/'done.json').read_bytes())
    f.check(meta['trained'] == f.sha(trained/'done.json') and meta['tiles'] == f.sha(tiles/'done.json')
            and lock['capture'] == align['capture'] == f.sha(capture/'done.json'), 'H2 inputs')
    f.check(tuple(meta['labels']) == e.CODES and e.CODES[4] == 'sync' and
            tuple(meta['arms']) == e.ARMS and tuple(meta['seeds']) == tuple(f.SEEDS)
            and meta['steps'] == e.STEPS and meta['public'] == info['public']
            and meta['target'] == TARGET and meta['mapper'] == e.MAPPER, 'H2 configuration')
    for k, pin in meta['files'].items():
        f.check(Path(k).name == k and f.sha(events/k) == pin, 'H2 seal')
    with np.load(prep/'public.npz') as data:
        obs = e.view(data, device)
        ids = e.geometry_addresses(data)
        geo = torch.as_tensor(public_geometry(data, ids)[0], device=device)
    book = purchases(tiles, 'geometry')
    f.check(np.array_equal(ids, book['ids']), 'public geometry')
    bank = f.hidden(capture, info['index'], device)
    files, trace = {}, {}
    for fold in range(4):
        rows, test = f.fold_ids(fold)
        _, proxy = e.supervised(target, rows, ids, device)
        first = receipts(book, rows, [0, 1, 2, 3], device)
        for seed in f.SEEDS:
            inputs = {}
            for name, side in [('surface', 'hy'), ('depth', 'geo')]:
                link = e.same_fold(mapper, align, side, fold, device)
                st, d = e.frozen(trained, lock, seed, fold, bank, obs, link,
                                 torch.as_tensor(ids, device=device), device, name)
                inputs[name] = e.represent(geo, obs.g, st, d, 'relation')[rows]
            for mode in VARIANTS:
                x = inputs['depth'] if mode == 'depth' else inputs['surface']
                model, history = train(x, first, proxy, mode, seed)
                key = f'{mode}_{seed}_{fold}'
                trace[key] = history
                file = out/(key+'.pt')
                with file.open('xb') as fp:
                    torch.save(dict(state=model.state_dict(), seed=seed, fold=fold, mode=mode,
                                    train=rows.tolist(), test=test.tolist()), fp)
                files[file.name] = f.sha(file)
                print(key, history[-1], flush=True)
    del bank
    with (out/'training.json').open('x') as fp:
        json.dump(trace, fp, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    with (out/'frozen.json').open('x') as fp:
        json.dump(files, fp, indent=2)
    files['frozen.json'] = f.sha(out/'frozen.json')
    submit(out, trained, events, meta, obs, prep, tiles, addresses(tickets), device, files)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(files=files, variants=VARIANTS, seeds=f.SEEDS, steps=e.STEPS,
                       trained=meta['trained'], events=f.sha(events/'done.json'),
                       tiles=meta['tiles'], tickets=f.sha(tickets), target=TARGET,
                       peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                       seconds=time.monotonic()-start), fp, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
