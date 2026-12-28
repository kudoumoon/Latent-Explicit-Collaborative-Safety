"""E4.67-C26 V11 frozen linear probe, CPU only.

python -B -m experiments.E4_67C26_update.raw OUT ROOT

Fit a tile response code from old-slot means, once per layer. Move the
same projection inside the 2x2 tile at inference. A sub-ray probes only
its own token, the four-token mean, or the opposite token. Compare all
three before/after geometric selection. Scores rank evidence, not safety.
"""
from collections import Counter
import os
from pathlib import Path
import resource
import sys

import numpy as np

from experiments.E4_67C2_local.geometry import bank_check, check, ray, sweep
from experiments.E4_67C22_segment import layer
from experiments.E4_67C24_reader import native as n


LAYERS = ('B15', 'B33')
POOLS = ('mean', 'matched', 'reversed', 'shift')
SCOPES = ('all', 'legal', 'top96')
CODE_RIDGE = .1
READOUT_RIDGE = .01


def rays(k, poses, moves):
    """C2 nominal ray samples in native [top-left, TR, BL, BR] order."""
    bank_check(moves)
    check(k.shape == (3, 3) and poses.shape == (len(poses), 4, 4)
          and np.isfinite(k).all() and np.isfinite(poses).all(), 'camera layout')
    y, x = np.indices((15, 26)).reshape(2, -1)
    r = ray(k, 32*x[:, None]+[7.5, 23.5, 7.5, 23.5],
            32*y[:, None]+[7.5, 7.5, 23.5, 23.5])
    depth = (np.arange(80)+.5)*.05
    q = np.zeros((34, len(poses)*390, 4, 80), bool)
    geo = np.empty((len(poses), 390, 16))
    for j, t in enumerate(poses):
        world = r @ t[:3, :3].T
        p = (world[:, :, None, :]*depth[:, None]+t[:3, 3]).reshape(-1, 3)
        geo[j, :, :3] = world.mean(1)
        geo[j, :, 3:] = np.r_[t[:3].ravel(), (j+1)/11]
        for a, hit in enumerate(sweep(p, moves)):
            q[a, j*390+hit//320, hit//80 % 4, hit % 80] = True
    check(np.array_equal(q.any((1, 2, 3)), n.USE), 'C2 movement coverage')
    return q, geo.reshape(-1, 16)


def hidden(path, feature, desc, train):
    import torch
    from experiments.E4_67C7F_relations.native import token_ids

    stamp = path.stat().st_ctime_ns
    check(n.sha(path) == desc['pin'], 'activation digest')
    obj = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
    slots = desc['slots']
    ids = token_ids(np.arange(slots*390))
    check(torch.equal(ids.flatten().sort().values, torch.arange(1560, (slots+1)*1560)),
          'must exhaust old grid only')
    bank = {}
    for b in n.LAYERS:
        h = obj['blocks'][b]['hidden']
        check(h.shape == ((slots+5)*1560, 2048) and h.dtype == torch.bfloat16, 'raw HY grid')
        tokens = h[ids].double().numpy()
        check(np.isfinite(tokens).all(), 'nonfinite old slot')
        mean = tokens.mean(1)
        if b == 33:
            ref, = n._fields(feature, desc['sha'], ('H',))
            check(np.array_equal(mean, ref), 'C2 mean replay')
        bank[f'B{b}'] = mean if train else tokens
    check(path.stat().st_ctime_ns == stamp, 'capture drift')
    return bank


def panel(base, split):
    fi, gi, keys = n._panel(base, split)
    paths = n._sources(base, fi, keys)
    for key in keys:
        print('reading', split, key, flush=True)
        file = key+'.npz'
        k, poses, moves = n._fields(base/n.GEOMETRY/file, gi[key]['sha'], ('K', 'poses', 'moves'))
        check(len(poses) == fi[key]['slots'], 'pose binding')
        bank = hidden(paths[key], base/n.FEATURE/file, fi[key], split == 'train')
        q, bank['G'] = rays(k, poses, moves)
        yield key, gi[key], moves, bank, q


def codes(q, truth):
    """Solve one training-only 22-command response inverse per tile.

    A shared intercept allows scores even outside the nominal ray mask.
    All-zero targets have the exact all-zero minimizer.
    """
    check(q.shape[:2] == truth.shape and truth.dtype == bool, 'target layout')
    rows = truth.any(0)
    v = np.zeros((len(rows), q.shape[-1]+1))
    if rows.any():
        x = np.ones((int(rows.sum()), len(q), v.shape[1]))
        x[:, :, :-1] = q[:, rows].mean(2).transpose(1, 0, 2)
        xt = x.transpose(0, 2, 1)
        y = truth[:, rows].T[:, :, None].astype(float)
        v[rows] = (xt @ np.linalg.solve(x @ xt+CODE_RIDGE*np.eye(len(q)), y))[:, :, 0]
    return v


def fit(rows):
    """Equal group, history within group, tile within history. FP64."""
    groups = Counter(row['group'] for row in rows)
    weight = [1./(len(groups)*groups[r['group']]*len(r['G'])) for r in rows]
    means, scales, result = {}, {}, {}
    for key in (*LAYERS, 'G'):
        mu = sum(w*r[key].sum(0) for w, r in zip(weight, rows, strict=True))
        norm = np.sqrt(sum(w*np.square(r[key]-mu).sum()
                           for w, r in zip(weight, rows, strict=True)))
        check(norm > 0 and np.isfinite(norm), 'constant bank')
        means[key], scales[key] = mu, norm
    for arm in (*LAYERS, 'G'):
        streams = ('G',) if arm == 'G' else ('G', arm)
        width = 1+sum(len(means[k]) for k in streams)
        gram = READOUT_RIDGE*np.eye(width)
        rhs = np.zeros((width, rows[0]['target'].shape[1]))
        for w, r in zip(weight, rows, strict=True):
            x = np.column_stack([np.ones(len(r['G']))] +
                                [(r[k]-means[k])/scales[k] for k in streams])
            gram += w*(x.T @ x)
            rhs += w*(x.T @ r['target'])
        beta = np.linalg.solve(gram, rhs)
        check(np.isfinite(beta).all(), 'nonfinite fit')
        # Convert to affine coefficients for original units, preserving the bias.
        start = 1
        for k in streams:
            block = beta[start:start+len(means[k])]
            block /= scales[k]
            beta[0] -= means[k] @ block
            start += len(means[k])
        result[arm] = beta
    return result


def train(base):
    from experiments.E4_67C7F_relations.predict import training_moves

    rows, records = [], {}
    for key, info, m, bank, q in panel(base, 'train'):
        use = training_moves(m)
        count, = n._fields(base/n.GEOMETRY/(key+'.eval.npz'), info['evaluation'], ('count',))
        check(count.shape == q.shape[:2] and (count >= 0).all(), 'train counts')
        truth = count[use] > 0
        rows.append(dict(bank, group=info['group'], target=codes(q[use], truth)))
        records[key] = dict(actions=np.flatnonzero(use).tolist(), cells=len(bank['G']),
                            positives=int(truth.sum()), outside=int((truth & ~q[use].any((2, 3))).sum()))
    check(sum(len(v['actions']) for v in records.values()) == 616, 'train movements')
    return fit(rows), records


def masks(q):
    count = q.sum((2, 3), dtype=np.int64)
    legal = count > 0
    check(np.array_equal(legal.any(1), n.USE), 'empty query')
    top = np.argsort(-count, axis=1, kind='stable')[:, :96]
    keep = np.zeros_like(legal)
    np.put_along_axis(keep, top, True, axis=1)
    return dict(all=np.broadcast_to(n.USE[:, None], legal.shape), legal=legal, top96=keep & legal)


def responses(q, code):
    """code is [tile, quadrant, depth + intercept]. One score per tile."""
    check(code.shape == (*q.shape[1:3], q.shape[-1]+1) and q.shape[2] == 4,
          'quadrant dimensions')
    return np.einsum('atpd,tpd->at', q, code[..., :-1])/4 + code[..., -1].mean(1)


def fields(bank, q, weights):
    g = np.column_stack((np.ones(len(bank['G'])), bank['G']))
    geo = g @ weights['G']
    out = {'G': responses(q, np.broadcast_to(geo[:, None], (len(g), 4, geo.shape[1])))}
    for b in LAYERS:
        beta = weights[b]
        bias = (g @ beta[:g.shape[1]])[:, None]
        h = bank[b] @ beta[g.shape[1]:]
        shifted = np.roll(h.reshape(-1, 15, 26, 4, h.shape[2]), 13, axis=2).reshape(h.shape)
        for name, z in zip(POOLS, (np.broadcast_to(h.mean(1, keepdims=True), h.shape),
                                  h, h[:, ::-1], shifted), strict=True):
            out[b+'_'+name] = responses(q, z+bias)
    for name in POOLS:
        out['both_'+name] = (out['B15_'+name]+out['B33_'+name])/2
    return out


def top_four(score, mask):
    check(np.isfinite(score[mask]).all(), 'invalid site score')
    z = np.where(mask, score, -np.inf)
    order = np.argsort(-z, axis=1, kind='stable')[:, :4]
    first = np.take_along_axis(z, order, 1)[:, 0]
    return np.where(np.take_along_axis(mask, order, 1), order, -1), np.where(n.USE, first, np.nan)


def predict(base, weights):
    results = []
    for key, info, moves, bank, q in panel(base, 'dev'):
        row = dict(key=key, group=info['group'], moves=moves)
        values = fields(bank, q, weights)
        for scope, mask in masks(q).items():
            row[scope] = np.pad(mask, ((0, 0), (0, n.MAX_CELLS-mask.shape[1])))
            for name, scores in values.items():
                tag = scope+'__'+name
                row['order__'+tag], row['peak__'+tag] = top_four(scores, mask)
        results.append(row)
    return n._stack(results)


def score(base, x):
    """Only called after sealing V11 predictions. Join frozen C4 for context."""
    _, gi, keys = n._panel(base, 'dev')
    check(np.array_equal(keys, x['key'])
          and np.array_equal([gi[i]['group'] for i in keys], x['group']), 'development order')
    files = n._receipt(base/n.CONTROL, n.C4)['predictions']
    truths = []
    for i, k in enumerate(keys):
        label, count = n._fields(base/n.GEOMETRY/(k+'.eval.npz'), gi[k]['evaluation'],
                                 ('labels', 'count'))
        mask, risk, site = n._fields(base/n.CONTROL/(k+'.npz'), files[k],
                                    ('mask', 'joint', 'joint_source'))
        width = count.shape[1]
        check(mask.shape == count.shape and np.array_equal(mask, x['legal'][i, :, :width])
              and not x['all'][i, :, width:].any() and x['all'][i, n.USE, :width].all()
              and (count >= 0).all() and not count[label != 'BLOCK'].any(), 'C4 binding')
        order, _ = top_four(site, mask)
        truths.append(dict(label=label, proof=np.pad(count > 0, ((0, 0), (0, n.MAX_CELLS-width))),
                           order__C4=order, peak__C4=risk))
    y = n._stack(truths)
    labels, proof, group = y['label'], y['proof'], x['group']
    block, witness = labels == 'BLOCK', proof.any(2)
    h, a, b = layer.mirrors(labels)
    check((block.sum(), (labels[:, n.USE] == 'FREE').sum(), (labels == 'CONTACT').sum(),
           witness.sum(), len(h), witness[h, a].sum(), len(np.unique(group))) ==
          (139, 617, 3, 105, 55, 35, 11), 'V11 denominators')
    y['mirrors'] = np.column_stack((h, a, b))
    counts = {s: dict(cells=int(x[s].sum()), positives=int((proof & x[s]).sum()),
                      witnessed=int((proof & x[s]).any(2).sum())) for s in SCOPES}
    check((counts['legal']['cells'], counts['top96']['cells'], counts['top96']['positives'])
          == (809570, 72210, 5483), 'C24 selection replay')
    single, indicators = {}, {}
    names = [key[7:] for key in x if key.startswith('order__')]
    for tag in names+['C4']:
        src = y if tag == 'C4' else x
        scope = 'legal' if tag == 'C4' else tag.split('__')[0]
        z, order = src['peak__'+tag], src['order__'+tag]
        check(np.isnan(z[:, 1]).all() and np.isfinite(z[:, n.USE]).all(), 'movement score')
        valid, idx = order >= 0, np.maximum(order, 0)
        check(np.array_equal(valid, x[scope].sum(2, keepdims=True) > np.arange(4))
              and np.take_along_axis(x[scope], idx, 2)[valid].all(), 'address selection')
        hit = valid & np.take_along_axis(proof, idx, 2)
        one, four = hit[..., 0], hit.any(2)
        rows = np.arange(len(z))[:, None]
        ranked = layer.MOVE[np.argsort(-z[:, layer.MOVE], axis=1, kind='stable')]
        queue = np.zeros_like(block)
        queue[rows, ranked[:, :4]] = True
        check(queue.sum() == 92 and not queue[:, 1].any(), 'queue budget')
        correct = z[h, a] > z[h, b]
        y['hit__'+tag], y['queue__'+tag] = hit, queue
        single[tag] = dict(first=int(one.sum()), four=int(four.sum()),
                           reads=int((valid & ((np.cumsum(hit, 2)-hit) == 0)).sum()),
                           queue=int((one & queue).sum()), queue_block=int((queue & block).sum()),
                           queue_ties=int((z[rows[:, 0], ranked[:, 3]] ==
                                           z[rows[:, 0], ranked[:, 4]]).sum()),
                           mirror=int(correct.sum()), ties=int((z[h, a] == z[h, b]).sum()),
                           joint=int((correct & one[h, a]).sum()),
                           joint4=int((correct & four[h, a]).sum()))
        indicators[tag] = dict(first=one, four=four, queue=one & queue)
    check([single['C4'][k] for k in ('first', 'four', 'queue', 'mirror', 'joint')] ==
          [87, 96, 39, 28, 21], 'C4 replay')
    comparisons = {}
    for s in SCOPES:
        for bname in (*LAYERS, 'both'):
            tag = s+'__'+bname+'_matched'
            refs = [s+'__'+bname+'_'+mode for mode in POOLS if mode != 'matched']
            refs += [s+'__G', 'C4']
            if bname == 'both':
                refs.extend(s+'__'+k+'_matched' for k in LAYERS)
            if s != 'legal':
                refs.append('legal__'+bname+'_matched')
            comparisons[tag] = {
                ref: {key: layer.paired(value, indicators[ref][key], block, group)
                      for key, value in indicators[tag].items()} for ref in refs}
    return dict(panel=dict(movements=759, block=139, witnessed=105, mirror=55,
                           mirror_witness=35, queue_budget=92, scope=counts),
                single=single, paired=comparisons), y


def save(path, data):
    with path.open('xb') as f:
        np.savez(f, **data)
    return n.sha(path)


def run(out, root):
    import torch
    from experiments.E4_67CR_inventory.extract import PINS
    from experiments.E4_67C11_value.intake import dump

    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only job')
    torch.set_num_threads(3)
    base = root/'outputs'
    weights, records = train(base)
    path = out/'weights.npz'
    config = dict(seed=None, code_ridge=CODE_RIDGE, readout_ridge=READOUT_RIDGE,
                  train=records, weights=save(path, weights), raw=list(PINS),
                  features=n.FEATURES, geometry=n.GEOM, code=n.sha(Path(__file__)))
    check(n.sha(path) == config['weights'], 'weight drift')
    with np.load(path, allow_pickle=False) as f:
        x = predict(base, dict(f))
    path = out/'predictions.npz'
    config['predictions'] = save(path, x)
    seal = dump(out/'seal.json', config)
    print('sealed', seal, flush=True)
    check(n.sha(path) == config['predictions'], 'prediction drift')
    with np.load(path, allow_pickle=False) as f:
        summary, y = score(base, dict(f))
    done = dict(seal=seal, predictions=config['predictions'], weights=config['weights'],
                private=save(out/'private.npz', y), summary=dump(out/'summary.json', summary),
                control=n.C4, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('done', dump(out/'done.json', done), flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
