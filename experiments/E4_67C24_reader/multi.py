"""C24-B. Two native HY blocks on the V11 panel.

    python -m experiments.E4_67C24_reader.multi OUT ROOT export
    python -m experiments.E4_67C24_reader.multi OUT ROOT cpu CACHE PIN

ROOT contains the historical outputs. CACHE is a completed export, with PIN
the externally registered SHA-256 of its done.json. All output paths are new.
"""
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C7F_relations.predict import training_moves
from experiments.E4_67CR_inventory.extract import PINS
from experiments.E4_67C22_segment import layer as prior
from wms.safemove import require
from . import native, train


BUDGET = 96
SPLITS = ('train', 'dev')
INPUTS = dict(native=list(PINS), features=native.FEATURES, geometry=native.GEOM)
FITS = ('H', 'B33', 'geo', 'local')
MODES = FITS + ('roll', 'static')
FIELDS = ('keys', 'group', 'slots', 'width', 'legal', 'ids')


def save(path, arrays):
    with path.open('xb') as f:
        np.savez(f, **arrays)
    return digest(path)


def compact(x, use):
    """Each history owns a compact FP64 bank. Zero is reserved for padding."""
    mask = x['mask'] & use[..., None]
    sources = [np.unique(a[m]) for a, m in zip(x['index'], mask, strict=True)]
    size = max(map(len, sources))
    h = np.zeros((len(mask), size+1, *x['h'].shape[1:]), dtype=np.float64)
    index = np.zeros(mask.shape, dtype=np.int64)
    for i, chosen in enumerate(sources):
        require(len(chosen) > 0 and chosen.min() > 0, 'empty history or padding source')
        h[i, 1:len(chosen)+1] = x['h'][chosen]
        raw = x['index'][i][mask[i]]
        local = np.searchsorted(chosen, raw)
        require(np.array_equal(chosen[local], raw), 'source identity')
        index[i][mask[i]] = local+1
    geo = np.concatenate((x['geo'], x['q']), axis=-1)
    data = {key: x[key] for key in ('keys', 'group', 'slots', 'moves', 'width', 'legal')}
    data.update(h=h, index=index, geo=geo, segment=x['segment'], mask=mask,
                ids=np.where(mask, x['ids'], -1))
    train.validate(data)
    return data


def collect(root, split):
    x = native.load(root, split, k=BUDGET)
    if split == 'train':
        # C7-F excludes STOP, the original command, HELD and near-parallel queries.
        use = np.stack([training_moves(m) for m in x['moves']])
        truth = native.targets(root, x, split)
        data = compact(x, use)
        data['y'] = np.where(use, truth['labels'] == 'BLOCK', -1)
        data['proof'] = truth['proof'] & data['mask']
    else:
        require(split == 'dev', 'V11 split')
        data = compact(x, np.broadcast_to(native.USE, x['moves'].shape[:2]))
    return data


def export(out, root):
    """Freeze blind movement inputs and eligible training targets only."""
    torch.set_num_threads(3)
    receipts = {}
    for split in SPLITS:
        data = collect(root, split)
        path = out/(split+'.npz')
        receipts[split] = dict(sha=save(path, data), bytes=path.stat().st_size,
                               histories=len(data['keys']), bank=list(data['h'].shape),
                               queries=int(data['mask'].any(2).sum()))
        print(split, receipts[split], flush=True)
        del data
    pin = dump(out/'done.json', dict(stage='C24-B export', inputs=INPUTS, files=receipts,
                                     budget=BUDGET, native=digest(Path(native.__file__)),
                                     code=digest(Path(__file__))))
    print('done.json', pin, flush=True)


def read(path, pin):
    require(digest(path) == pin, 'array archive digest')
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def validate(data, split):
    fields = set(FIELDS) | set(train.FIELDS)
    n = 28 if split == 'train' else 23
    require(set(data) == (fields | {'y', 'proof'} if split == 'train' else fields),
            'cache target isolation')
    train.validate(data)
    mask, ids, legal = (data[k] for k in ('mask', 'ids', 'legal'))
    require(mask.shape == ids.shape == (n, 34, BUDGET) and legal.dtype == bool
            and legal.shape == (n, 34, native.MAX_CELLS)
            and np.array_equal(data['width'], legal.sum(2))
            and np.array_equal(ids >= 0, mask) and (ids[~mask] == -1).all()
            and np.array_equal(data['index'] > 0, mask)
            and data['h'].dtype == np.float64 and data['h'].shape[2:] == (2, 2048)
            and not data['h'][:, 0].any(), 'cache layout')
    use = np.broadcast_to(native.USE, (n, 34))
    if split == 'train':
        use = np.stack([training_moves(m) for m in data['moves']])
        require(np.array_equal(use, data['y'] >= 0) and not (data['proof'] & ~mask).any(),
                'C7-F exclusions')
    require(np.array_equal(mask.sum(2), np.minimum(data['width'], BUDGET)*use)
            and np.take_along_axis(legal, np.maximum(ids, 0), 2)[mask].all(),
            'nominal tile support')
    ordered = np.sort(ids, 2)
    require(not ((np.diff(ordered, axis=2) == 0) & (ordered[:, :, 1:] >= 0)).any(),
            'duplicate proposed tile')


def inputs(root, cache=None, pin=None):
    if cache is not None:
        receipt = native._receipt(cache, pin, 'done.json')
        require(receipt['stage'] == 'C24-B export' and receipt['inputs'] == INPUTS
                and receipt['budget'] == BUDGET and receipt['native'] == digest(native.__file__),
                'cache provenance')
    panels = []
    for split in SPLITS:
        data = (collect(root, split) if cache is None else
                read(cache/(split+'.npz'), receipt['files'][split]['sha']))
        validate(data, split)
        _, gi, keys = native._panel(root/'outputs', split)
        require(np.array_equal(data['keys'], keys) and
                np.array_equal(data['group'], [gi[key]['group'] for key in keys]),
                'cache split')
        panels.append(data)
    return panels


def check_order(order, mask):
    can = order >= 0
    require(order.shape == (*mask.shape[:2], 4) and order.dtype.kind == 'i'
            and (order >= -1).all() and (order < mask.shape[2]).all()
            and np.array_equal(can, np.arange(4) < mask.sum(2, keepdims=True))
            and np.take_along_axis(mask, np.maximum(order, 0), 2)[can].all(),
            'four-address order')
    ranked = np.sort(order, 2)
    require(not ((np.diff(ranked, axis=2) == 0) & (ranked[:, :, 1:] >= 0)).any(),
            'repeated query')


def predict(out, tr, dev, device):
    groups = np.arange(len(tr['keys']))[:, None]  # One history per training unit.
    rows = np.arange(len(dev['keys']))
    outputs = {k: dev[k] for k in (*FIELDS, 'moves', 'mask')}
    traces = {}
    for mode in FITS:
        model, traces[mode] = train.fit(out/(mode+'.pt'), tr, tr['y'], tr['proof'],
                                        groups, mode, device, batch_groups=4)
        for name in (('H', 'roll') if mode == 'H' else (mode,)):
            r, w, order, static = train.infer(model, dev, rows, 4, device, roll=name == 'roll')
            outputs['logit__'+name] = r
            outputs['site__'+name] = w
            outputs['idx__'+name] = order
            if name == 'H':
                outputs.update(logit__static=r, site__static=w, idx__static=static)
    for name in MODES:
        check_order(outputs['idx__'+name], dev['mask'])
    require(np.array_equal(outputs['idx__H'][..., 0], outputs['idx__static'][..., 0]),
            'static first query')
    return outputs, traces


def c4_order(root, x, y):
    """Score the original joint source ordering on all legal C4 addresses."""
    base = root/'outputs'
    _, gi, keys = native._panel(base, 'dev')
    files = native._receipt(base/native.CONTROL, native.C4)['predictions']
    queries, hits = [], []
    for key in keys:
        source, = native._fields(base/native.CONTROL/(key+'.npz'), files[key], ('joint_source',))
        count, = native._fields(base/native.GEOMETRY/(key+'.eval.npz'), gi[key]['evaluation'],
                                ('count',))
        idx = np.argsort(-source, axis=1, kind='stable')[:, :4]
        valid = np.isfinite(np.take_along_axis(source, idx, 1))
        queries.append(np.where(valid, idx, -1))
        hits.append(valid & (np.take_along_axis(count, idx, 1) > 0))
    order, hit = np.stack(queries), np.stack(hits)
    check_order(order, x['legal'])
    require(np.array_equal(order[..., 0], y['c4_top']) and
            np.array_equal(hit[..., 0], y['c4_hit']), 'C4 nomination replay')
    return order, hit


def outcomes(root, x, modes=MODES):
    """Only invoked on predictions re-opened after the blind seal."""
    y = native.targets(root, x, 'dev')
    y['order__C4'], y['hit__C4'] = c4_order(root, x, y)
    y['risk__C4'] = y['c4_risk']
    for name in modes:
        idx = x['idx__'+name]
        check_order(idx, x['mask'])
        col = np.maximum(idx, 0)
        y['order__'+name] = np.where(idx >= 0, np.take_along_axis(x['ids'], col, 2), -1)
        y['hit__'+name] = (idx >= 0) & np.take_along_axis(y['proof'], col, 2)
        risk = np.exp(-np.logaddexp(0., -x['logit__'+name]))
        risk[:, 1] = np.nan
        y['risk__'+name] = risk
    return y


def paid_queries(order, hits):
    """An all-miss hypothetical sequence is charged only through the first proof."""
    require(order.shape == hits.shape and hits.dtype == bool and not hits[order < 0].any(),
            'unsupported hit')
    return (order >= 0) & (np.cumsum(hits, 2)-hits == 0)


def metrics(x, y, modes=MODES):
    names = modes+('C4',)
    labels, witness, group = y['labels'], y['witness'], x['group']
    block = labels == 'BLOCK'
    free = (labels == 'FREE') & native.USE
    contact = labels == 'CONTACT'
    h, a, b = prior.mirrors(labels)
    kept = y['proof'].any(2)
    legal = y['proof_count'] > 0
    require((labels.shape, len(np.unique(group)), len(np.unique(group[block.any(1)])),
             block.sum(), free.sum(), contact.sum(), witness.sum(), len(h)) ==
            ((23, 34), 11, 9, 139, 617, 3, 105, 55), 'C22-L denominators')
    require(not (witness & ~block).any() and not (kept & ~legal).any()
            and not (legal & ~witness).any(), 'proof nesting')
    panel = dict(histories=23, groups=11, block_groups=9, stop=23, movements=759, BLOCK=139,
                 FREE=617, CONTACT=3, mirrors=55, witnessed=105, legal=int(legal.sum()),
                 kept=int(kept.sum()), lost_projection=int((witness & ~legal).sum()),
                 lost_budget=int((legal & ~kept).sum()), raw_proofs=int(y['raw_count'].sum()),
                 legal_proofs=int(y['proof_count'].sum()), kept_proofs=int(y['proof'].sum()),
                 legal_addresses=int(x['width'].sum()), selected_addresses=int(x['mask'].sum()),
                 mirrored_witness=int(witness[h, a].sum()), mirrored_kept=int(kept[h, a].sum()),
                 queue_cost=23*4, queue_ceiling=prior.ceiling(witness),
                 retained_ceiling=prior.ceiling(kept))
    scores = np.stack([y['risk__'+name] for name in names], 2)
    queue, ties = prior.schedule(scores)
    single, cross = {}, {}
    y['mirrors'] = np.column_stack([h, a, b])
    for j, name in enumerate(names):
        r, q = scores[..., j], queue[..., j]
        hits = y['hit__'+name]
        one, four = hits[..., 0], hits.any(2)
        require(not (four & ~witness).any() and (q.sum(1) == 4).all(), 'invalid hit or queue')
        strict, tied = r[h, a] > r[h, b], r[h, a] == r[h, b]
        alarm = r >= .5
        err = (r[:, native.USE]-block[:, native.USE])**2
        paid = paid_queries(y['order__'+name], hits)
        y['queue__'+name], y['paid__'+name] = q, paid
        single[name] = dict(
            brier=float(err.mean()),
            brier_macro=float(np.mean([err[group == g].mean() for g in np.unique(group)])),
            block_alarm=int(alarm[block].sum()), free_alarm=int(alarm[free].sum()),
            contact_alarm=int(alarm[contact].sum()),
            unwitnessed_alarm=int(alarm[block & ~witness].sum()),
            mirror_strict=int(strict.sum()), mirror_ties=int(tied.sum()),
            mirror_joint=int((strict & one[h, a]).sum()),
            mirror_joint4=int((strict & four[h, a]).sum()),
            top_hits=int(one.sum()), four_hits=int(four.sum()), reads4=int(paid.sum()),
            first_hit_by_read=(paid & hits).sum((0, 1)).tolist(),
            queued_block=int(q[block].sum()), queued_free=int(q[free].sum()),
            queued_contact=int(q[contact].sum()), boundary_ties=int(ties[:, j].sum()),
            queue_ceiling=int((q & witness).sum()), address_ceiling=prior.ceiling(one),
            queue_hits=int((q & one).sum()), queue_original=int((q & one)[:, 0].sum()),
            queue_without_alarm=int((q & one & ~alarm).sum()),
            mirror_queued_joint=int((strict & one[h, a] & q[h, a]).sum()))
        cross[name] = {addr: int((q & y['hit__'+addr][..., 0]).sum()) for addr in names}
    require([single['C4'][k] for k in ('top_hits', 'queue_hits', 'mirror_strict',
                                      'mirror_joint', 'block_alarm', 'free_alarm')] ==
            [87, 39, 28, 21, 47, 49], 'C22-L frozen control')
    diffs = {}
    for name in names:
        hits = y['hit__'+name]
        diffs[name] = dict(top=hits[..., 0], four=hits.any(2),
                           queue=y['queue__'+name] & hits[..., 0])
    paired = {name: {k: prior.paired(v, diffs[name][k], block, group)
                     for k, v in diffs['H'].items()} for name in names if name != 'H'}
    return dict(panel=panel, single=single, cross=cross, H_vs=paired)


def run(out, root, device, cache=None, pin=None):
    train.settings(device)
    tr, dev = inputs(root, cache, pin)
    predictions, traces = predict(out, tr, dev, device)
    custom = dict(histories=len(tr['keys']), eligible=int((tr['y'] >= 0).sum()),
                  proof=int(tr['proof'].sum()), batch_groups=4, group_size=1,
                  seed=train.SEED, epochs=train.EPOCHS, budget=BUDGET)
    del tr, dev
    path = out/'predictions.npz'
    receipt = dict(inputs=INPUTS, cache=pin, script=digest(__file__), config=custom,
                   training=dump(out/'training.json', traces), predictions=save(path, predictions))
    seal = dump(out/'seal.json', receipt)
    print('sealed', seal, receipt['predictions'], flush=True)
    x = read(path, receipt['predictions'])
    y = outcomes(root, x)
    summary = metrics(x, y)
    done = dict(receipt, seal=seal, control=native.C4, memory=train.memory(device),
                private=save(out/'private.npz', y), summary=dump(out/'summary.json', summary))
    print('done.json', dump(out/'done.json', done), flush=True)


if __name__ == '__main__':
    dest, project, mode, *extra = sys.argv[1:]
    if mode == 'export':
        require(not extra, 'export arguments')
        export(Path(dest), Path(project))
    else:
        require(mode in ('cpu', 'cuda') and len(extra) in (0, 2), 'reader arguments')
        args = (Path(extra[0]), extra[1]) if extra else ()
        run(Path(dest), Path(project), mode, *args)
