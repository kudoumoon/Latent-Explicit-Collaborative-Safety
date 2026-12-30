"""M2. Conditional HY swaps after sealing the four-fold F3 training predictions.

python -B -m experiments.E4_68M_relations.intervene OUT ROOT PREP CAP TARGET OWNERS FIELD MAPPER TRAIN

Only done.json may be shared. Private arrays have axes seed, matched case in
roster order, version (original/matched/clear), history (BLOCK/legal), action.
The four-state probabilities have a final axis in the training class order.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.exchange import Pack, samples
from experiments.E4_68G_relations.surface_swap import validate_cases
from .train import (ARMS, EPOCHS, FIELD, MAP, OWNERS, TARGET, SourceRelation, f,
                    features, inputs, predict, same_fold, seal, setup, truth)

METHODS = ('bound', 'geometry', 'unbound', 'union')
VERSIONS = ('original', 'matched', 'clear')
LEVELS = [*map(str, f.SEEDS), 'mean']


def exchange(image, matched, clear):
    """Two independent transplants of B9/B21/H at tap 48. Never edit the bank."""
    f.check(image.ndim == 4 and image.shape[:2] == (2, len(f.TAPS)) and f.TAPS[-1] == 48,
            'paired HY slots')
    for ids in (matched, clear):
        f.check(ids.ndim == 1 and ids.dtype.kind in 'iu' and len(ids)
                and ((ids >= 0) & (ids < image.size(2))).all(), 'tap-48 addresses')
    f.check(len(matched) == len(clear) and
            len(np.unique(np.concatenate([matched, clear]))) == 2*len(clear), 'matched masks')
    batch = image.repeat(3, 1, 1, 1)
    for j, ids in enumerate((matched, clear), 1):
        index = torch.as_tensor(ids, device=image.device, dtype=torch.long)
        donor = image[:, -1].index_select(1, index).flip(0)
        batch[2*j:2*j+2, -1].index_copy_(1, index, donor)
    return batch


def checkpoint(folder, meta, arm, seed, fold, device):
    path = folder/f'{arm}_{seed}_{fold}.pt'
    f.check(f.sha(path) == meta['files'][path.name], 'checkpoint hash')
    saved = torch.load(path, weights_only=True, map_location='cpu')
    train, test = f.fold_ids(fold)
    f.check((saved['arm'], saved['seed'], saved['fold']) == (arm, seed, fold)
            and saved['train'] == train.tolist() and saved['test'] == test.tolist(),
            'checkpoint fold identity')
    net = SourceRelation(arm).to(device)
    net.load_state_dict(saved['state'])
    return net.eval(), test


def swap_pair(net, bank, x, h, k, masks):
    image = exchange(bank[[h, k]], masks['matched'], masks['clear'])
    # Keep the same two batch positions under all treatments. Repeated inputs
    # in distinct vector lanes can differ at the last bit even with no HY.
    inputs = tuple(v[[h, k]] for v in x)
    records = []
    for block in image.split(2):
        pred = net(block, inputs)
        records.append(torch.cat((pred['risk'].sigmoid()[..., None], pred['logp'].exp(),
                                  pred['fixed'][..., None], pred['risk'][..., None]), -1))
    z = torch.stack(records).cpu().numpy()
    f.check(np.isfinite(z).all() and (z[..., 5] == z[:1, ..., 5]).all(), 'fixed path drift')
    if net.arm == 'geometry':
        f.check((z == z[:1]).all(), 'geometry control changed')
    return z


def replay(folder, meta, arm, seed, common, edges, bank, cases):
    path = folder/f'{arm}_{seed}.npz'
    f.check(f.sha(path) == meta['files'][path.name], 'prediction hash')
    with np.load(path) as archive:
        saved = {key: archive[key] for key in ('risk', 'state', 'site')}
    seen, rows = np.zeros(39, int), {}
    for fold, edge in enumerate(edges):
        x = (*common, *edge)
        net, test = checkpoint(folder, meta, arm, seed, fold, bank.device)
        # Exact replay with train.predict's original batch shapes on every OOF action.
        result = predict(net, x, bank, test)
        for key, values in result.items():
            f.check(np.isfinite(values).all() and np.array_equal(values, saved[key][test]),
                    f'OOF drift {arm} {seed} {fold} {key}')
        seen[test] += 1
        for j, (parent, h, k, _, _, masks, *_) in enumerate(cases):
            if parent % 4 == fold:
                f.check(h in test and k in test and j not in rows, 'pair fold')
                rows[j] = swap_pair(net, bank, x, h, k, masks)
    f.check((seen == 1).all() and len(rows) == len(cases), 'missing OOF replay')
    z = np.stack([rows[j] for j in range(len(cases))])
    ids = np.asarray([[r[1], r[2]] for r in cases])
    # Batch size two may change the last bits. Always subtract the same-batch baseline.
    drift = {}
    for key, actual in [('risk', z[:, 0, ..., 0]), ('state', z[:, 0, ..., 1:5])]:
        expected = saved[key][ids]
        drift[key] = float(np.abs(actual-expected).max())
        f.check(drift[key] < 1.e-5, 'pair replay '+key)
    f.check(np.array_equal(z[:, 0, ..., 0] >= .5, saved['risk'][ids] >= .5), 'pair alarm drift')
    print(arm, seed, 'pair replay', drift, flush=True)
    return z, saved['risk'][ids], drift


def levels(data):
    """Append the ensemble probability before any threshold or difference."""
    f.check(len(data) == len(f.SEEDS), 'seed roster')
    mean = data.mean(0, dtype=float, keepdims=True).astype(np.float32)
    return np.concatenate((data, mean)).astype(float)


def describe(v, parents):
    """Rows are pairs, columns are seeds and their mean. No public identifiers."""
    f.check(np.isfinite(v).all() and v.ndim == 2 and len(v) == len(parents), 'effects')
    if not len(v):
        return dict(n=0, parents=0)
    groups = np.unique(parents)
    by = np.stack([v[parents == g].mean(0) for g in groups])

    def signs(x):
        return dict(positive=(x > 0).sum(0).tolist(), negative=(x < 0).sum(0).tolist(),
                    tie=(x == 0).sum(0).tolist())

    return dict(n=len(v), mean=v.mean(0).tolist(), mean_abs=np.abs(v).mean(0).tolist(),
                **signs(v), parents=len(by), macro=by.mean(0).tolist(), parent_sign=signs(by))


def effect(values, parents, groups):
    """Axes pair, level, version, history, action (flipped, stable). Keep h-k throughout."""
    delta = values[:, :, :1] - values[:, :, 1:]
    out = {}
    for label, change in (('matched', delta[:, :, 0]), ('clear', delta[:, :, 1]),
                          ('matched_vs_clear', delta[:, :, 0]-delta[:, :, 1])):
        gap = change[:, :, 0] - change[:, :, 1]
        item = out[label] = dict(drop=describe(change[:, :, 0, 0], parents),
                                 rise=describe(-change[:, :, 1, 0], parents),
                                 paired=describe(gap[:, :, 0], parents))
        for key, mask in groups.items():
            item[key] = dict(stable=describe(gap[mask, :, 1], parents[mask]),
                             selective=describe(gap[mask, :, 0]-gap[mask, :, 1], parents[mask]))
    return out


def decisions(alarm, code, contact):
    """Axes pair, level, version, history. Count each recipient, including repeats."""
    result = {}
    for key, mask in [('block', code > 0), ('free', (code == 0) & ~contact), ('contact', contact)]:
        sub = alarm.transpose(0, 3, 1, 2)[mask]
        before = sub[:, :, 0]
        group = result[key] = dict(n=len(sub), original=before.sum(0).tolist())
        for j, label in enumerate(VERSIONS[1:], 1):
            after = sub[:, :, j]
            group[label] = dict(added=(~before & after).sum(0).tolist(),
                                removed=(before & ~after).sum(0).tolist())
    return result


def report(data, cases, code, contact, arm):
    parents = np.array([r[0] for r in cases])
    histories = np.array([[r[1], r[2]] for r in cases])
    stable = np.array([bool(r[4]) for r in cases])
    # Pad absent controls with the primary column. All stable scores first filter by stable.
    actions = np.array([[r[3], r[4][0] if r[4] else r[3]] for r in cases])
    ix = (histories[:, :, None], actions[:, None, :])
    states, touch = code[ix], contact[ix]
    f.check((states[:, :, 0] == [2, 0]).all(), 'flip source order')
    same = states[:, 0, 1] == states[:, 1, 1]
    switch = stable & ~same
    f.check((np.sort(states[switch, :, 1], axis=1) == [1, 3]).all(), 'stable source switch')
    groups = dict(all_stable=stable, unchanged=stable & same, active_switch=switch)
    # Slice actions per pair. Every version receives the same two commands.
    selected = np.take_along_axis(data, actions[None, :, None, None, :, None], axis=4)
    p = levels(selected[..., 0]).swapaxes(0, 1)
    alarm = p >= .5
    result = dict(risk=effect(p, parents, groups), alarm=effect(alarm.astype(int), parents, groups))
    if arm != 'union':
        active = levels(selected[..., 3:5]).sum(-1).swapaxes(0, 1)
        result['active'] = effect(active, parents, groups)
    counts = result['decisions'] = dict(flipped=decisions(alarm[..., 0], states[..., 0], touch[..., 0]))
    for name, mask in groups.items():
        counts[name] = decisions(alarm[mask, ..., 1], states[mask, ..., 1], touch[mask, ..., 1])
    return result


def roster(cases, bank):
    """Keep unmatched cases and actual tap-48 energy alongside F's five-tap matching energy."""
    for parent, h, k, d, stable, masks, energy, bias, valid in cases:
        e48 = (bank[h, -1]-bank[k, -1]).square().mean(-1).cpu().numpy()
        row = dict(parent=int(parent), h=int(h), k=int(k), d=int(d), stable=stable,
                   true=masks['true'].tolist(), matched_control='matched' in masks)
        for name in VERSIONS[1:]:
            if name in masks:
                ids = masks[name]
                row[name] = dict(ids=ids.tolist(), energy=energy[ids].tolist(),
                                 energy48=e48[ids].tolist(), bias=bias[ids].tolist(),
                                 valid=valid[ids].tolist())
        yield row


@torch.no_grad()
def main(out, root, prep, cap, target, owners, field, mapper, folder):
    os.umask(0o077)
    device = setup()
    info = inputs(prep, cap)
    common, maps = features(prep, field, mapper, device)
    code = truth(target, owners)
    pins = dict(public=info['public'], capture=f.sha(cap/'done.json'), field=FIELD,
                mapper=MAP, target=TARGET, owners=OWNERS, pin=f.sha(root/'SHA256SUMS'),
                order=info['order'])
    meta = json.loads((folder/'done.json').read_bytes())
    f.check(all(meta[k] == v for k, v in pins.items()) and meta['seeds'] == list(f.SEEDS)
            and meta['epochs'] == EPOCHS and meta['arms'] == list(ARMS), 'training seal')
    with np.load(prep/'public.npz') as public, np.load(target) as labels:
        action, y, contact = public['action'], labels['y'], labels['contact']
    f.check(np.array_equal(code > 0, y) and np.array_equal(action, action[::3].repeat(3, 0)),
            'physical roster')
    bank = f.hidden(cap, info['index'], device)
    all_cases = list(samples(Pack(root), y, action, common, bank))
    validate_cases(all_cases, y, action)
    cases = [r for r in all_cases if 'matched' in r[5]]
    path = out/'roster.json'
    with path.open('x') as stream:
        json.dump(list(roster(all_cases, bank)), stream, allow_nan=False)
    files = {path.name: f.sha(path)}
    f.write(out, 'labels', dict(code=code, contact=contact), files)
    results, drift = {}, {}
    for arm in METHODS:
        source = 'geo' if arm == 'geometry' else 'hy'
        edges = [same_fold(mapper, maps, source, fold, device) for fold in range(4)]
        rows = [replay(folder, meta, arm, seed, common, edges, bank, cases) for seed in f.SEEDS]
        data = np.stack([r[0] for r in rows])
        saved = np.stack([r[1] for r in rows])
        drift[arm] = [r[2] for r in rows]
        f.write(out, arm, dict(risk=data[..., 0], state=data[..., 1:5], fixed_logit=data[..., 5],
                               risk_logit=data[..., 6], oof_risk=saved), files)
        f.check(np.array_equal(levels(data[:, :, 0, ..., 0]) >= .5, levels(saved) >= .5),
                'ensemble alarm drift')
        results[arm] = report(data, cases, code, contact, arm)
    seal(out, files=files, inputs=pins, train=f.sha(folder/'done.json'), script=f.sha(Path(__file__)),
         levels=LEVELS, threshold=.5, audit_actions=y.size, exact_oof=['risk', 'state', 'site'],
         pair_drift=drift, flips=len(all_cases), matched=len(cases),
         stable=sum(bool(r[4]) for r in cases), results=results,
         peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
         scope='F3 train. Only matched vs clear HY tiles at 48, with original transport and '
               'sensors. F matches on all five taps. Drop and rise are BLOCK loss and legal '
               'gain. Paired is their sum. Stable retains the same history order. Selective '
               'subtracts stable from flipped. Matched minus clear within pair. Parent macro '
               'weights each contributing parent once. Decision counts repeat recipients. '
               'Fixed invariance is architectural. No candidate execution.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
