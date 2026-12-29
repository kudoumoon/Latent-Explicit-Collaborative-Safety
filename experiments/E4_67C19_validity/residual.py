"""C19-C. Learn to locate strict witnesses missed by coarse depth on C5 only."""
import io
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import feedback as fb, intent, transfer

PINS = dict(C5=transfer.PARENT, bank=intent.BANK,
            C4='ec09731bab70bde3fbe736e07c0fef46422ae696f5fa4ba4ee11782365012acf',
            C18='15a9917072fe6f51e27e75d8fdec2f2aa049bf7ac8018f1dccd6abc5e537064d')
PANEL = 'd77cc204df6908c0da27935ac323e2654dafeb8500eae02a615b5696e4d1a061'
FIT = ('H', 'E', 'opposite_H', 'RGB')
METHODS = FIT + ('anchor', 'min_gap', 'rgb_delta', 'C17_H')
SENSITIVITY = tuple('empty_'+k for k in FIT)
LAYOUTS = {'C5': (24, 7), 'C4': (18, 5), 'C18': (12, 9)}
FIELDS = ('ids', 'old', 'gap', 'low', 'H', 'RGB', 'base')


def load(folder, panel, name, fields):
    receipt = check(folder, PINS[panel])
    blob = _checked(folder/(name+'.npz'), receipt[name])
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        return {k: archive[k] for k in fields}


def validate_counts(x, n):
    require(x.shape == (n, 2, 9, 3) and x.dtype.kind == 'i'
            and (x >= 0).all() and (x <= 1024).all()
            and (np.diff(x, axis=-1) >= 0).all(), 'invalid physical counts')


def validate(a, panel):
    groups, events = LAYOUTS[panel]
    n = groups*events
    for key in ('old', 'low'):
        validate_counts(a[key], n)
    ids = a['ids']
    require(ids.shape == (n, 2, 9) and ids.dtype.kind == 'i'
            and np.array_equal(ids, ids[:, :, 4:5]+26*d.DY+d.DX)
            and all(len(np.unique(row)) == 18 for row in ids)
            and ((ids >= 0) & (ids < 390)).all()
            and ((ids[..., 4] % 26 > 0) & (ids[..., 4] % 26 < 25)).all(),
            'address registration')
    require(a['base'].shape == (n, 2, 3) and np.isin(a['base'], d.OUTCOMES).all()
            and a['gap'].shape == a['old'].shape
            and np.array_equal(a['gap'] < -d.EPS, a['old'] > 0)
            and all(a[k].shape == ids.shape and np.isfinite(a[k]).all() for k in ('H', 'RGB'))
            and np.isfinite(a['gap']).all(), 'observation fields')
    for k in ('ids', 'gap', 'old'):
        by_group = a[k].reshape(groups, events, -1)
        require((by_group == by_group[:, :1]).all(), 'old prefix mismatch')
    if panel == 'C4':
        p, seen = a['prefix'], a['seen']
        require(p.shape == (18, 6) and (p == p[:, :1]).all() and len(np.unique(p)) == 18
                and seen.dtype == bool and np.array_equal(seen, np.tile([True]*5+[False], 18))
                and np.array_equal(a['i'], np.flatnonzero(seen))
                and np.array_equal(a['all_base'][seen], a['base']), 'C4 revisit order')


def design(a, mode):
    """One direction, one measured address, one nested action length per row."""
    require(mode in FIT, 'modality')
    gap, old = a['gap'], a['old']
    prior = old > 0
    cols = [fb.LENGTH, gap, abs(gap), prior, np.log1p(old),
            abs(d.DX[:, None]), abs(d.DY[:, None])]
    if mode != 'E':
        visual = a['H'][:, ::-1] if mode == 'opposite_H' else a[mode]
        delta = visual[..., :, None]-visual[..., None, :]
        rank = (delta > 0).sum(-1) + .5*(delta == 0).sum(-1)
        for v in (visual[..., None], rank[..., None]):
            cols.extend([v, v*prior])
    return np.stack(np.broadcast_arrays(*cols), -1)


def train(a, counts):
    validate_counts(counts, len(a['base']))
    keep = a['low'] == 0
    y = counts[keep] > 0
    params = {}
    empty = keep.all(2)
    full = np.broadcast_to(empty[:, :, None], keep.shape)
    subset = counts[full] > 0
    estimable = bool(subset.any() and not subset.all())
    for mode in FIT:
        features = design(a, mode)
        for j, v in enumerate(fb.fit(features[keep], y)):
            params[f'{mode}_{j}'] = v
        if estimable:
            for j, v in enumerate(fb.fit(features[full], subset)):
                params[f'empty_{mode}_{j}'] = v
    return params, dict(total_tiles=int(keep.size), used_tiles=int(y.size), positive_tiles=int(y.sum()),
                        empty_actions=int(empty.sum()), empty_positive_tiles=int(subset.sum()),
                        empty_fit='fitted' if estimable else 'unavailable_single_class',
                        recoverable_actions=int((empty & counts.any(2)).sum()))


def methods(plan):
    present = [k in plan for k in SENSITIVITY]
    require(all(present) or not any(present), 'incomplete sensitivity controls')
    return METHODS + SENSITIVITY if all(present) else METHODS


def opportunity(empty, prior, passed, available, original):
    eligible = empty & passed & available
    return dict(empty_pass_recoverable=int(eligible.sum()),
                no_old=int((eligible & ~prior).sum()),
                original_not_requested=int((eligible & ~original).sum()),
                no_old_original_not_requested=int((eligible & ~prior & ~original).sum()))


def nominate(a, params, original_rank, original_request):
    empty = (a['low'] == 0).all(2)
    require(original_request.shape == empty.shape and original_request.dtype == bool
            and not (original_request & (a['base'] != 'PASS')).any(), 'original request')
    plan = dict(empty=empty, request=empty & (a['base'] == 'PASS'), original=original_request,
                prior=(a['old'] > 0).any(2), ids=a['ids'], base=a['base'],
                anchor=np.full(empty.shape, 4), min_gap=a['gap'].argmin(2), C17_H=original_rank)
    plan['rgb_delta'] = np.broadcast_to(a['RGB'].argmax(2)[..., None], empty.shape)
    for mode in FIT + SENSITIVITY:
        if mode in SENSITIVITY and 'empty_H_0' not in params:
            continue
        state = tuple(params[f'{mode}_{j}'] for j in range(3))
        scores = fb.predict(state, design(a, mode.removeprefix('empty_')))
        require(np.isfinite(scores).all(), 'nonfinite scores')
        plan[mode+'_scores'] = scores
        plan[mode] = scores.argmax(2)
    for name in methods(plan):
        k = plan[name]
        require(k.shape == empty.shape and k.dtype.kind == 'i'
                and ((k >= 0) & (k < 9)).all(), 'invalid first address')
    return plan


def review(plan, counts):
    base, request = plan['base'], plan['request']
    validate_counts(counts, len(base))
    require(np.array_equal(request, plan['empty'] & (base == 'PASS')), 'review scope')
    hits, decisions = {}, {}
    for k in methods(plan):
        first = np.take_along_axis(counts, plan[k][:, :, None], 2).squeeze(2) > 0
        hits[k] = first
        decisions[k] = fb.certify(base, request, first, np.ones_like(first))
    return dict(hits, available=counts.any(2), supported_tiles=(counts > 0).sum(2)), decisions


def compare(plan, first, final, truth, events, repeats):
    base, empty, request = plan['base'], plan['empty'], plan['request']
    danger = truth == 'PENETRATION'
    missed = danger & (base == 'PASS')
    available = first['available']
    require(truth.shape == base.shape and np.isin(truth, d.Y).all()
            and not (available & ~danger).any(), 'evidence contradicts truth')

    def total(mask):
        return int(mask.sum())

    def by_layout(mask):
        return mask.reshape(len(base)//repeats, -1).sum(1).tolist()

    def summary(mask):
        return dict(actions=total(mask), danger=total(mask & danger),
                    available=total(mask & available), missed=total(mask & missed),
                    reachable_missed=total(mask & missed & available),
                    queries=total(mask & request),
                    original_queries=total(mask & plan['original']),
                    original_fixed=total(mask & missed & plan['original'] & first['C17_H']),
                    uniform_first=float(first['supported_tiles'][mask].sum()/9),
                    uniform_fixed=float(first['supported_tiles'][mask & request & missed].sum()/9),
                    first={k: total(mask & first[k]) for k in methods(plan)},
                    fixed={k: total(mask & missed & (final[k] == 'REJECT')) for k in methods(plan)})

    def paired(mask, other):
        gain = mask & first['H'] & ~first[other]
        loss = mask & ~first['H'] & first[other]
        return dict(gain=total(gain), loss=total(loss), gain_by_layout=by_layout(gain),
                    loss_by_layout=by_layout(loss))

    scopes = dict(empty=empty, old_support=empty & plan['prior'],
                  no_old_support=empty & ~plan['prior'], coarse_present=~empty,
                  original_omission=empty & ~plan['original'] & request)
    arms = {k: dict(**d.counts(truth, base, final[k]),
                    first_by_layout=by_layout(empty & first[k]),
                    fixed_by_layout=by_layout(missed & (final[k] == 'REJECT')),
                    H_vs_first=paired(empty, k), H_vs_fixed=paired(missed & request, k))
            for k in methods(plan)}
    cross = opportunity(empty, plan['prior'], base == 'PASS', available, plan['original'])
    return dict(V3=d.counts(truth, base, base), by_method=arms, intersection=cross,
                scopes={k: summary(v) for k, v in scopes.items()},
                by_event={k: summary(empty & (events == k)[:, None, None]) for k in np.unique(events)},
                by_length=[summary(empty & (np.arange(3) == j)) for j in range(3)],
                empty_danger_by_layout=by_layout(empty & danger),
                empty_missed_by_layout=by_layout(empty & missed),
                queries_by_layout=by_layout(request),
                audit_blocks=len(base)*18, depths_per_logical_query=32*32)


def evaluate(folder, panel, a, plan, hits, final):
    groups, repeats = LAYOUTS[panel]
    if panel == 'C4':
        data = load(folder, panel, 'private', ('truth', 'unseen', 'events', 'layout'))
        y = data['truth']
        require(np.array_equal(data['layout'], np.repeat(np.arange(groups), repeats))
                and np.array_equal(data['unseen'], y.reshape(groups, repeats, 2, 3)),
                'C4 paired worlds')
        blind = transfer.unseen_summary(data['unseen'], a['all_base'][~a['seen']])
        require(blind['conflicting_units'] == 48 and blind['unsafe_pass'] == 20
                and blind['normal_reject'] == 43, 'C4 unseen baseline')
    else:
        data = load(folder, panel, 'private', ('y', 'events'))
        y = data['y']
    events = data['events'].reshape(groups, repeats)
    require((events == events[:1]).all() and len(np.unique(events)) == repeats,
            'event registration')
    stats = compare(plan, hits, final, y, events.ravel(), repeats)
    expected = (32, 160, 300, 48) if panel == 'C4' else (13, 210, 366, 59)
    keys = ('PENETRATION_PASS', 'PENETRATION_REJECT', 'FREE_PASS', 'CONTACT_PASS')
    require(tuple(stats['V3']['table'][k] for k in keys) == expected, 'baseline mismatch')
    if panel == 'C4':
        stats['no_revisit'] = blind
    return stats, data


def main(out, source, bank, c4, c18):
    hashes = {}

    def freeze(name, data):
        path = out/(name+'.npz')
        hashes[name] = d.seal(path, data)
        return _npz(path, hashes[name], data)

    require(check(source, PINS['C5'])['bank'] == PINS['bank'], 'training parent')
    x = load(source, 'C5', 'observed', FIELDS)
    validate(x, 'C5')
    schedule = load(bank, 'bank', 'schedule', ('ids', 'signature'))
    signatures = schedule['signature'].reshape(24, 7)
    require(np.array_equal(x['ids'], schedule['ids']) and (signatures == signatures[:, :1]).all()
            and len(np.unique(signatures)) == 24, 'training history alignment')
    counts = load(bank, 'bank', 'measurements', ('counts',))['counts']
    weights, train_stats = train(x, counts)
    original = load(source, 'C5', 'requests', ('H_request',))
    train_stats['in_sample_opportunity'] = opportunity(
        ~x['low'].any(2), x['old'].any(2), x['base'] == 'PASS', counts.any(2), original['H_request'])
    weights = freeze('weights', weights)
    require(check(c4, PINS['C4'])['c17a'] == PINS['C5']
            and check(c18, PINS['C18'])['source'] == PANEL
            and check(c18, PINS['C18'])['weights'] == PINS['C4'], 'transfer parents')
    panels = {'C4': c4, 'C18': c18}
    observations, plans, replies, decisions = {}, {}, {}, {}
    for panel, folder in panels.items():
        extra = ('prefix', 'i', 'seen', 'all_base') if panel == 'C4' else ()
        a = load(folder, panel, 'observed', FIELDS+extra)
        validate(a, panel)
        observations[panel] = a
        original = load(folder, panel, 'requests', ('H_rank', 'H_request'))
        plan = nominate(a, weights, original['H_rank'], original['H_request'])
        plans[panel] = freeze(panel+'_requests', plan)
    # No transfer measurement may be opened until both schedules have been sealed.
    for panel, folder in panels.items():
        counts = load(folder, panel, 'replies', ('counts',))['counts']
        first, final = review(plans[panel], counts)
        replies[panel] = freeze(panel+'_replies', first)
        decisions[panel] = freeze(panel+'_decisions', final)
    summary = dict(training=train_stats)
    for panel, folder in panels.items():
        summary[panel], data = evaluate(folder, panel, observations[panel], plans[panel],
                                        replies[panel], decisions[panel])
        freeze(panel+'_private', data)
    dump(out/'done.json', dict(parents=PINS, script=digest(__file__), feedback=digest(fb.__file__),
                               **hashes, summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
