"""C24. Score sealed CF predictions. Future mesh evidence is evaluation-only."""
from pathlib import Path

import numpy as np
from scipy.special import expit

from experiments.E4_67C11_value.intake import digest
from experiments.E4_67C16_value import decision, score as c16
from experiments.E4_67C17_intent import natural
from experiments.E4_67C22_segment import learn_score, split
from experiments.E4_67C23_relation import contrast, relation
from wms.safemove import require


HEADS = ('C17', 'C23', 'H')
K = 4


def validate(x):
    """Reject wrapped indices, duplicate addresses and overwritten references."""
    shape = x['actions'].shape[:2]
    require(shape == (90, 34) and x['ids'].shape == (90, 144)
            and all(k in x for k in ('risk__H', 'idx__H', 'idx__direct')), 'C24 panel')
    for key, v in x.items():
        if key.startswith(('idx__', 'risk__')):
            require(key.split('__', 1)[1] not in
                    ('C17', 'C17_geo', 'C23', 'G', 'X', 'dual_geo', 'V3_fifo'),
                    'reserved comparison')
        if key.startswith('risk__'):
            require(v.shape == shape and np.isfinite(v).all(), 'nonfinite or missing logits')
        if key.startswith('idx__'):
            require(v.shape == (*shape, K) and v.dtype.kind in 'iu'
                    and (v >= 0).all() and (v < 144).all()
                    and (np.diff(np.sort(v, -1), axis=-1) > 0).all(), 'four distinct addresses')


def location(address):
    """Zero-based slot, reference frame and centre of the 12 x 12 source cell."""
    slot, cell = divmod(int(address), 30*52)
    row, col = divmod(cell, 52)
    require(0 <= slot < 12, 'source grid')
    return dict(id=int(address), slot=slot, frame=4*slot, uv=[12*col+6, 12*row+6])


def indices(ids, addresses):
    """Decode archived C17 addresses without re-ranking scores or assuming tie order."""
    match = ids[:, None, None, :] == addresses[..., None]
    require(addresses.shape[-1] == K and (match.sum(-1) == 1).all()
            and (np.diff(np.sort(addresses, -1), axis=-1) > 0).all(), 'C17 source grid')
    return match.argmax(-1)


def frozen_v3(labels, decisions):
    """Keep separate reference outcomes, V3 decisions and unassessed classes."""
    states = ('PASS', 'REJECT', 'UNKNOWN', 'NA')
    require(labels.shape == decisions.shape and np.isin(labels, c16.LABELS).all()
            and np.isin(decisions, states).all(), 'V3 census')
    table = {t: {s: int(((labels == t) & (decisions == s)).sum()) for s in states}
             for t in c16.LABELS}
    return dict(counts=table, requests=0, revised_decisions=None)


def coverage(raw):
    """Cross every queue with every address policy, including a fixed-order reference."""
    can = raw['actions'].any(-1) & (raw['v3'] == 'UNKNOWN')
    pending = can & (raw['label'] == 'BLOCK')
    fifo = c16.queues(decision.triage(np.zeros(can.shape), can), can, K)
    raw['queue__V3_fifo'] = fifo
    queues = {k[7:]: v for k, v in raw.items() if k.startswith('queue__')}
    hits = {k[5:]: v for k, v in raw.items() if k.startswith('hit__')}
    ref = pending & queues['H'] & hits['H']
    result = {}
    for name, take in queues.items():
        require(take.dtype == bool and take.shape == can.shape and not (take & ~can).any()
                and np.array_equal(take.sum(1), np.minimum(K, can.sum(1))), 'queue accounting')
        sources = {}
        for key, found in hits.items():
            selected = take & found & pending
            sources[key] = dict(hit=int(selected.sum()), gain_H=int((ref & ~selected).sum()),
                                loss_H=int((~ref & selected).sum()))
        result[name] = dict(selected=int(take.sum()), requests=int(take.sum())*K,
                            selected_by_label={k: int((take & (raw['label'] == k)).sum())
                                               for k in c16.LABELS}, sources=sources)
    return dict(eligible=int(can.sum()), pending=int(pending.sum()), queues=result,
                reference='V3_fifo takes the first eligible canonical columns per history',
                endpoint='Offline direct evidence on queued BLOCK actions only',
                physical_review=None)


def example(raw, pair):
    """No identity, permission, or veto can be inferred from an offline hit."""
    result = []
    for flat in pair:
        i, j = divmod(int(flat), raw['actions'].shape[1])
        item = dict(history=i, column=j, scene=int(raw['scene'][i]),
                    movement=raw['actions'][i, j].tolist(), label=str(raw['label'][i, j]),
                    v3=str(raw['v3'][i, j]), heads={})
        for name in HEADS:
            score = float(raw['risk__'+name][i, j])
            idx = raw['idx__'+name][i, j]
            proof = raw['proof'][i, j, idx]
            places = [dict(**location(raw['ids'][i, k]), direct=bool(hit))
                      for k, hit in zip(idx, proof, strict=True)]
            queued = bool(raw['queue__'+name][i, j])
            review = ('offline_hit' if proof.any() else 'offline_no_hit') if queued else 'unqueued'
            item['heads'][name] = dict(logit=score, score=float(expit(score)), alert=score >= 0,
                                       sources=places, direct=bool(proof.any()), review=review)
        result.append(item)
    return result


def changes(raw, panel):
    """Paired wins/losses. Pick the first example in original panel order per direction."""
    rows = raw['row__'+panel]
    d, f = rows.T
    label = raw['label'].ravel()
    n = raw['actions'].shape[1]
    i, j = d//n, f//n
    require((label[d] == 'BLOCK').all() and (label[f] == 'FREE').all()
            and (raw['scene'][i] == raw['scene'][j]).all(), 'paired orientation')
    if panel == 'within':
        require((i == j).all(), 'mismatched histories')
    else:
        a = raw['actions'].reshape(-1, 3)
        require(panel == 'across' and (i != j).all() and np.array_equal(a[d], a[f]),
                'mismatched movements')
    events = {}
    for name in HEADS:
        scores = raw['risk__'+name].ravel()
        ordered = scores[d]-scores[f] > relation.TOL
        hit = raw['hit__'+name].ravel()[d]
        events[name] = dict(ordered=ordered, direct=hit, joint=ordered & hit)
    result = {}
    for left, right in (('H', 'C17'), ('H', 'C23'), ('C23', 'C17')):
        entry = {}
        for key, v in events[left].items():
            ref = events[right][key]
            gain, loss = v & ~ref, ref & ~v
            effect = v.astype(int)-ref.astype(int)
            equal = [effect[d == k].mean() for k in np.unique(d)]
            delta = np.bincount(raw['scene'][i], weights=effect, minlength=22)
            entry[key] = dict(gain=int(gain.sum()), loss=int(loss.sum()),
                              action_mean=float(np.mean(equal)), scene_delta=delta.astype(int).tolist())
            if key in ('ordered', 'joint'):
                for tag, mask in [('gain', gain), ('loss', loss)]:
                    entry[key][tag+'_case'] = (example(raw, rows[np.flatnonzero(mask)[0]])
                                               if mask.any() else None)
        result[left+'_vs_'+right] = entry
    return dict(pairs=len(rows), danger_actions=len(np.unique(d)), comparisons=result)


def evaluate(out: Path, scored: Path, c23: Path, x: dict) -> dict:
    """Read the two prior receipts and score all candidates after prediction sealing."""
    validate(x)
    stamp = split.check(c23, contrast.SOURCE)
    require(stamp['script'] == digest(relation.__file__) and stamp['parents'] == split.PARENTS,
            'C23-A provenance')
    old = split.read(c23, 'predictions', stamp['predictions'],
                     ('actions', 'ids', 'risk__H', 'idx__H', 'idx__direct'))
    require(all(np.array_equal(x[k], old[k]) for k in ('actions', 'ids', 'idx__direct')),
            'C23 registration')
    inputs = dict(x, risk__C23=old['risk__H'], idx__C23=old['idx__H'])
    report, raw = learn_score.evaluate(scored, inputs)
    raw.update({k: v for k, v in inputs.items() if k.startswith(('risk__', 'idx__'))})
    raw['risk__C17'] = raw['prior__risk__H']
    meta = split.check(scored, learn_score.prev.E2)
    addresses, = natural.select(scored/'private.npz', meta['private'], ('addresses__H',))
    raw['idx__C17'] = indices(raw['ids'], addresses)
    require(np.array_equal(raw['hit__C17'],
                           np.take_along_axis(raw['proof'], raw['idx__C17'], axis=2).any(2)),
            'C17 offline hits')
    report['population']['C17_direct_order_differences'] = int(
        (raw['idx__C17'] != inputs['idx__direct']).any(-1).sum())
    require([(report['joint'][p]['C23']['ordered'], report['joint'][p]['C23']['joint'])
             for p in ('within', 'across')] == [(555, 198), (95, 38)], 'C23 replay')
    report['v3'] = frozen_v3(raw['label'], raw['v3'])
    report['coverage'] = coverage(raw)
    queues = report['coverage']['queues']
    require(queues['V3_fifo']['requests'] == 1408
            and all(queues[k]['sources'][a]['hit'] == v['hit']
                    for k, row in report['budget'].items() for a, v in row['sources'].items()),
            'equal-cost coverage replay')
    report['changes'] = {key: changes(raw, key) for key in ('within', 'across')}
    report['artifacts'] = dict(private=natural.save(out, 'private', raw),
                               C17=learn_score.prev.E2, C23=contrast.SOURCE)
    return report
