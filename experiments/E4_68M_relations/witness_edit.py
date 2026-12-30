"""M4. Paired interventions using a frozen prior roster plus a tighter matched subset."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import intervene as swap, witness_fit as fit
from .train import f, seal, inputs, truth, setup
from .witness import ARMS, Witness, Fixed, readout

EDIT = '02f87b2cc096c371ca9a5b5f37f19f51bcd3b7c75e49f4cd6cb64e323a0f7c19'


def strict(a, b, energy_a, energy_b, support):
    """Same two histories in the two columns. Test each existing match symmetrically."""
    i, j = support[:, a], support[:, b]
    return ((energy_a <= 2*energy_b) & (energy_b <= 2*energy_a)
            & ((i <= 2*j) & (j <= 2*i)).all(0))


def cases(training, meta, edit, groups, bank):
    f.check(f.sha(edit/'done.json') == EDIT, 'original matching')
    original = json.loads((edit/'done.json').read_bytes())
    f.check(f.sha(edit/'roster.json') == original['files']['roster.json'], 'roster')
    rows = json.loads((edit/'roster.json').read_bytes())
    scores = []
    for seed in f.SEEDS:
        path = training/f'geometry_{seed}.npz'
        f.check(f.sha(path) == meta['files'][path.name], 'geometry support')
        with np.load(path) as z:
            scores.append(np.exp(-np.logaddexp(0., -z['avail'].astype(float))
                                 -np.logaddexp(0., -z['point'].astype(float))))
    support = np.mean(scores, axis=0)
    result = dict(original=[], tight=[])
    for row in rows:
        if not row['matched_control']:
            continue
        h, k, d = row['h'], row['k'], row['d']
        f.check(groups[h] == groups[k] and h//3 == k//3 == row['parent'], 'roster components')
        x, y = (row[j] for j in ('matched', 'clear'))
        a, b = np.array(x['ids']), np.array(y['ids'])
        e = (bank[h, -1]-bank[k, -1]).square().mean(-1).cpu().numpy()
        f.check(np.allclose(e[a], x['energy48'], atol=0, rtol=1.e-5)
                and np.allclose(e[b], y['energy48'], atol=0, rtol=1.e-5), 'tap energy')
        keep = strict(a, b, e[a], e[b], support[[h, k], d])
        row['indices_kept'] = np.flatnonzero(keep).tolist()
        for name, use in [('original', np.ones_like(keep)), ('tight', keep)]:
            if use.any():
                result[name].append((int(groups[h]), h, k, d, row['stable'],
                                     dict(matched=a[use], clear=b[use])))
    f.check(len(rows) == 90 and len(result['original']) == 89, 'paired panel')
    return rows, result


def checkpoint(folder, meta, name, tr, test=None):
    path = folder/(name+'.pt')
    f.check(f.sha(path) == meta['files'][path.name], 'checkpoint')
    state = torch.load(path, weights_only=True, map_location='cpu')
    f.check(state['train'] == tr.tolist() and (test is None or state['test'] == test.tolist()),
            'cross-fold checkpoint')
    return state


def exchange(net, fixed, x, bank, h, k, masks, fitted):
    hs = np.array([h, k])
    views = fit.batch(x, hs)
    fixed_logit = fixed(views).cpu()
    images = swap.exchange(bank[[h, k]], masks['matched'], masks['clear'])
    result = {arm: [] for arm in fitted}
    for block in images.split(2):
        raw = net(block, views)
        local = {key: raw[key].cpu() for key in ('avail', 'point')}
        for arm, law in fitted.items():
            pred = readout(fit.margins(local, arm), fixed_logit, law)
            result[arm].append(torch.cat((pred['risk'][..., None], pred['state']), -1).numpy())
    for arm, items in result.items():
        y = np.stack(items)
        f.check(np.isfinite(y).all() and np.allclose(y[..., 1::2].sum(-1), 1-fixed_logit.sigmoid().numpy(),
                rtol=0, atol=1.e-6), 'fixed state drift')
        f.check(arm != 'geometry' or np.array_equal(y, np.broadcast_to(y[0], y.shape)),
                'geometry response')
        result[arm] = y
    return result


@torch.no_grad()
def main(out, data, group, prep, cap, target, owners, field, geo, training, edit):
    info = inputs(prep, cap)
    meta = json.loads((training/'done.json').read_bytes())
    f.check(meta['arms'] == list(ARMS) and meta['seeds'] == list(f.SEEDS)
            and meta['capture'] == f.sha(cap/'done.json') and meta['geo'] == fit.GEO
            and meta['group'] == fit.wide.GROUP and meta['dataset'] == fit.wide.DATA, 'training')
    device = setup()
    public, edges, _, folds, _ = fit.prepare(data, group, prep, field, geo, device)
    bank = f.hidden(cap, info['index'], device)
    code = truth(target, owners)
    with np.load(target) as t, np.load(data/'targets.npz') as z:
        contact, groups = t['contact'], z['component'][:39]
    rows, panels = cases(training, meta, edit, groups, bank)
    with (out/'roster.json').open('x') as fp:
        json.dump(rows, fp, allow_nan=False)
    files = {'roster.json': f.sha(out/'roster.json')}
    f.write(out, 'labels', dict(code=code, contact=contact, component=groups), files)
    effects = {key: {a: [] for a in ARMS} for key in panels}
    drift = {}
    for seed in f.SEEDS:
        for arm in ARMS[:-1]:
            names = (arm, 'unbound') if arm == 'witness' else (arm,)
            saved = {}
            for name in names:
                path = training/f'{name}_{seed}.npz'
                f.check(f.sha(path) == meta['files'][path.name], 'predictions')
                with np.load(path) as z:
                    saved[name] = {k: z[k] for k in ('risk','state','site','avail','point','fixed')}
            values = {key: {a: {} for a in names} for key in panels}
            for k, mask in enumerate(folds):
                test, train = np.flatnonzero(mask['test_core']), np.flatnonzero(mask['core'])
                x = (*public, *edges[k])
                net = Witness(arm).to(device).eval()
                fixed = Fixed().to(device).eval()
                record = checkpoint(training, meta, f'{arm}_{seed}_{k}', train, test)
                net.load_state_dict(record['state'])
                fixed.load_state_dict(checkpoint(training, meta, f'fixed_{seed}_{k}', train)['state'])
                fx = fixed(fit.batch(x, test)).cpu()
                raw = fit.frozen(net, x, bank, test)
                for name, law in record['readout'].items():
                    pred = readout(fit.margins(raw, name), fx, law)
                    replay = {**raw, **pred, 'fixed': fx}
                    for key, old in saved[name].items():
                        f.check(np.array_equal(replay[key].numpy(), old[test]), 'OOF replay '+key)
                for panel, selections in panels.items():
                    for i, (_, h, j, _, _, masks) in enumerate(selections):
                        if h in test:
                            f.check(j in test, 'orphan pair')
                            edited = exchange(net, fixed, x, bank, h, j, masks, record['readout'])
                            for name, prob in edited.items():
                                values[panel][name][i] = prob
            for key, selected in panels.items():
                if not selected:
                    continue
                ids = np.array([[r[1], r[2]] for r in selected])
                for name in names:
                    z = np.stack([values[key][name][i] for i in range(len(selected))])
                    old = saved[name]['risk'][ids]
                    error = float(np.max(np.abs(z[:, 0, ..., 0]-old)))
                    f.check(error < 1.e-5 and np.array_equal(z[:, 0, ..., 0] >= .5, old >= .5),
                            'matched batch drift')
                    drift[f'{key}_{name}_{seed}'] = error
                    effects[key][name].append((z, old))
            print('replayed', seed, arm, flush=True)
    results = {}
    for key, selected in panels.items():
        result = results[key] = dict(n=len(selected), stable=sum(bool(v[4]) for v in selected),
                                     blocks=sum(len(v[5]['matched']) for v in selected))
        if not selected:
            continue
        for name, records in effects[key].items():
            z, raw = (np.stack(x) for x in zip(*records, strict=True))
            f.check(np.array_equal(swap.levels(z[:, :, 0, ..., 0]) >= .5, swap.levels(raw) >= .5),
                    'ensemble drift')
            result[name] = swap.report(z, selected, code, contact, name)
            f.write(out, key+'_'+name, dict(risk=z[..., 0], state=z[..., 1:], oof=raw), files)
    seal(out, files=files, train=f.sha(training/'done.json'), edit=EDIT, panels=results,
         levels=swap.LEVELS, drift=drift, peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved(), scope='Frozen geometric maps, train only. '
         'Parent grouping here uses the 11 connected train components. No execution.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
