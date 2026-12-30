"""H2 conditional support training. No G4 out-of-fold table feeds training."""
import sys
import time
import json
from pathlib import Path

import numpy as np
import torch

from experiments.E4_68G_relations.surface import closest, RADIUS
from experiments.E4_68G_relations.surface_fit import (
    inputs, view, MAPPER, TARGET, f, setup, same_fold, checkpoint, geometry_addresses)
from experiments.E4_68G_relations.surface_risk import take
from .fit import network
from .evaluate import audit
from .ledger import (SourceModel, purchases, public_geometry, objective, FIELDS, coverage,
                     ARMS, CODES, r)
from .choice import order

STEPS = 60


def represent(geo, base, state, distances, mode):
    extra = torch.cat([state[:, None, :, None].expand(-1, 34, -1, 2, -1),
                       distances[..., None]/RADIUS], -1)
    if mode == 'misbound':
        extra = extra.roll(1, dims=2)
    if mode == 'simple':
        extra = torch.zeros_like(extra)
    return torch.cat((geo, base[:, :, None, None, None].expand(-1, -1, 4, 2, -1), extra), -1)


def schedule(fold):
    train, test = f.fold_ids(fold)
    batches = [test, *np.array_split(train, 3)]
    rows = np.concatenate(batches)
    f.check(np.array_equal(np.sort(rows), np.arange(39)), 'fold permutation')
    return batches, np.argsort(rows)


@torch.no_grad()
def frozen(trained, lock, seed, fold, bank, obs, links, ids, device, encoder):
    name = f'{encoder}_{seed}'
    model, test = checkpoint(trained, lock, name, seed, encoder, fold, device, network)
    def compute(rows):
        group = obs.subset(rows)
        idx = torch.as_tensor(rows, device=device)
        image = bank.index_select(0, idx) if encoder == 'surface' else None
        st, forecast = model.encode(group, image, tuple(x[idx] for x in links))
        return st, model.knots(group, st, forecast)

    # H1 predicted a whole held parent fold at once. Use that same kernel geometry.
    # Report the previous regrouping error independently without feeding it to training.
    batches, inverse = schedule(fold)
    jobs = [compute(rows) for rows in batches]
    states, motion = [torch.cat(values)[inverse] for values in zip(*jobs)]
    with np.load(trained/f'blind_{name}.npz') as archive:
        for key, tensor in [('motion', motion), ('state', states)]:
            f.check(np.array_equal(tensor[test].cpu().numpy(), archive[key][test]),
                    f'whole-fold replay drift {encoder} {seed} {fold} {key}')
    if fold == 0 and seed == 6802:
        old = [compute(rows) for rows in np.array_split(np.arange(39), 5)]
        for tag, values, reference in zip(('state', 'motion'), zip(*old), (states, motion)):
            err = abs(torch.cat(values)[test]-reference[test])
            print('regrouped', encoder, tag, err.max().item(), (err > 1.e-5).sum().item(),
                  'whole_fold_exact', flush=True)
        del old
    del jobs
    # Signed-learning H1 representations are always from THIS outer fold.
    h = torch.arange(39, device=device)[:, None]
    center = obs.center[h, ids][:, None]
    mid = center + motion[h, ids, 0][:, None] - .5*obs.actions[:, :, None]
    end = center + motion[h, ids, 1][:, None] - obs.actions[:, :, None]
    distance = torch.stack([closest(center, mid), closest(mid, end)], -1)
    return states[h, ids], distance


def fit(x, centers, book, y, proxy, covered, seed, mode):
    torch.manual_seed(seed)
    net = SourceModel(x.size(-1)).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.005, weight_decay=.01)
    losses = []
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        obj, parts = objective(net, x, centers, book, y, proxy, covered, mode != 'no_aux')
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        losses.append(parts)
    return net.eval(), torch.stack(losses).tolist()


def supervised(target, train, ids, device):
    # Sparse returns supervise retrieval of a labelled proxy, not absence of a physical event.
    with np.load(target) as t:
        y = t['y'][train]
        records = t['future_noncenter']
    h, d, frame, p, label = records[:, :5].T
    good = np.isin(h, train) & np.isin(frame, r.FRAMES) & (label == 1)
    sync = np.zeros((39, 34, r.PATCHES), bool)
    sync[h[good], d[good], p[good]] = True
    return tuple(torch.as_tensor(a, device=device, dtype=torch.bool)
                 for a in (y, take(sync[train], ids[train])))


def main(out, prep, capture, target, mapper, trained, tiles):
    device = setup()
    t0 = time.monotonic()
    f.check(f.sha(target) == TARGET and f.sha(mapper/'done.json') == MAPPER, 'frozen inputs')
    info, lock = inputs(prep, capture), audit(trained)
    align = json.loads((mapper/'done.json').read_bytes())
    f.check(lock['capture'] == align['capture'] == f.sha(capture/'done.json'), 'capture')
    with np.load(prep/'public.npz') as data:
        obs = view(data, device)
        ids = geometry_addresses(data)
        geometry, centers = public_geometry(data, ids)
        free = coverage(data)
        f.check(np.array_equal(free.any(-1), obs.g.cpu().numpy() > 0), 'free centres')
    book = purchases(tiles, 'geometry')
    f.check(np.array_equal(ids, book['ids']) and np.array_equal(centers[..., :2], book['old'])
            and np.array_equal(centers[..., 2], book['now']), 'all pre-query slots')
    geo = torch.as_tensor(geometry, device=device)
    bank = f.hidden(capture, info['index'], device)
    files, trace, predictions = {}, {}, {}
    seen = np.zeros(39, int)
    for fold in range(4):
        train, test = f.fold_ids(fold)
        seen[test] += 1
        mask = torch.as_tensor(centers[train], device=device)
        reply = {k: torch.as_tensor(book[k][train], device=device) for k in FIELDS}
        y, proxy = supervised(target, train, ids, device)
        links = {k: same_fold(mapper, align, v, fold, device)
                 for k, v in [('surface', 'hy'), ('depth', 'geo')]}
        for seed in f.SEEDS:
            latent = {k: frozen(trained, lock, seed, fold, bank, obs, edges,
                                torch.as_tensor(ids, device=device), device, k)
                      for k, edges in links.items()}
            for mode in ARMS:
                state, distance = latent['depth' if mode == 'depth' else 'surface']
                x = represent(geo, obs.g, state, distance, mode)
                model, log = fit(x[train], mask, reply, y, proxy, obs.g[train] > 0, seed, mode)
                tag = f'{mode}_{seed}_{fold}'
                trace[tag] = log
                with (out/(tag+'.pt')).open('xb') as fp:
                    torch.save(dict(state=model.state_dict(), seed=seed, fold=fold, mode=mode,
                                    train=train.tolist(), test=test.tolist()), fp)
                print(tag, log[-1], flush=True)
                with torch.no_grad():
                    scores, forecast = model(x[test])
                    if mode == 'relation':
                        swapped = represent(geo[test], obs.g[test], state[test].roll(1, dims=1),
                                            distance[test], mode)
                        alt, other = model(swapped)
                table = predictions.setdefault(f'{mode}_{seed}', {})
                fields = [('scores', scores), ('forecast', forecast.sigmoid())]
                if mode == 'relation':
                    fields.extend([('swapped', alt), ('wrong_reply', other.sigmoid())])
                for key, tensor in fields:
                    if key not in table:
                        table[key] = np.empty((39, *tensor.shape[1:]), dtype=np.float32)
                    table[key][test] = tensor.cpu().numpy()
    f.check((seen == 1).all(), 'out-of-fold predictions')
    for name, table in predictions.items():
        f.write(out, name, table, files)
    for arm in ARMS:
        if arm == 'no_aux':
            continue
        p = np.mean([predictions[f'{arm}_{seed}']['forecast'] for seed in f.SEEDS],
                    axis=0, dtype=float)[..., 0]
        ordering = {kind: order(p, kind) for kind in ('first', 'sum', 'cover')}
        for kind in ('sum', 'cover'):
            ordering['gap_'+kind] = order(p*(~free[:, :, None]), kind)
        f.write(out, arm+'_orders', ordering, files)
    with (out/'training.json').open('x') as fp:
        json.dump(trace, fp, allow_nan=False)
    for path in [out/'training.json', *out.glob('*.pt')]:
        files[path.name] = f.sha(path)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(files=files, steps=STEPS, arms=ARMS, seeds=f.SEEDS, labels=CODES,
                       trained=f.sha(trained/'done.json'), tiles=f.sha(tiles/'done.json'),
                       target=TARGET, public=info['public'], mapper=MAPPER,
                       peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                       seconds=time.monotonic()-t0), fp, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
