"""E4.68-B. Does reviewing one tile now add a missing penetration witness?

The .4 m command, pose at tick 12 and two same-state path extensions are fixed.
Each direction gets its own copy of V3. No extension or command is executed.
"""
import csv
from dataclasses import replace
import json

import numpy as np

from experiments.E4_67C11_value.intake import digest
from experiments.E4_67C25_response import rays
from experiments.E4_67C26_update import memory as m
from wms.safemove import require

d = m.d
CAPS = (28, 56, 112, 336)


def observed(cache, seg, prior):
    """No stored V3 verdicts, fresh counts, later request scores or targets."""
    stamp = m.check(cache, prior.serve.s.CACHE)
    require(digest(cache/'panel.npz') == stamp['panel'], 'observation cache')
    with np.load(cache/'panel.npz', allow_pickle=False) as f:
        panel = {k: f[k] for k in ('ids', 'low', 'RGB', 'old')}
    folder = seg.parent/prior.EVAL_DIR
    ref = m.check(folder, prior.EVAL)
    require(ref['trained'] == prior.SEG and ref['cache'] == prior.serve.s.CACHE
            and ref['C24'] == prior.c.C24 and ref['C25'] == prior.serve.s.PIN
            and digest(folder/'scores.npz') == ref['scores'], 'prior controls')
    with np.load(folder/'scores.npz', allow_pickle=False) as f:
        for tag, key in (('C24_H', 'C24_H'), ('C25', 'early'), ('C26', 'prefix_none')):
            score = f[key+'__chance'][..., 0, :]
            require(np.isfinite(score).all(), 'old proposal')
            # A proxy for location only. C26 emits logits, C24/C25 emit probabilities.
            panel[tag] = np.exp(-np.logaddexp(0., -score)) if tag == 'C26' else score
    return panel


def explicit(snap, axis):
    """Count only existing strict surface witnesses. Zero does not certify free."""
    require(snap.tick == 12 and tuple(snap.origin) == (0., 0., 1.) and not snap.reason
            and len(snap.surface) and np.isclose(axis @ axis, 1.), 'C5 snapshot')
    gap = np.stack([m.distances(snap.surface['p'], d.path(axis, l), m.Body.half)
                    - m.Body.radius for l in d.LENGTHS[1:]])
    return gap.min(1), (gap < -m.EPS).sum(1)


def histories(source, ids):
    """Commit only the 13 archived poses. Keep snapshots for isolated audit clones."""
    snapshots, margin, strict, peak = [], [], [], 0
    for i in range(len(ids)):
        name = f'{i:03d}.npz'
        cam = source.numeric('numeric/'+name, ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        obs = source.numeric(name, ('dep', 'old', 'axes', 'loc'))
        poses, axes = cam['camera_cv'], obs['axes']
        require(np.array_equal(poses[4], poses[8]) and np.array_equal(cam['K_rgb'], d.K)
                and np.array_equal(cam['t_s'], np.arange(13)/24) and axes.shape == (2, 2)
                and np.array_equal(ids[i], np.stack([d.slate(x) for x in obs['loc']]))
                and np.unique(ids[i]).size == 18, 'C5 registration')
        snap, events = m.history(obs['dep'], poses @ np.diag([1., -1., -1., 1.]))
        peak = max(peak, max(int(e['payload']) for e in events))
        snapshots.append((snap, axes, poses[8].copy(), int(events[-1]['payload'])))
        gaps, counts = zip(*(explicit(snap, axis) for axis in axes))
        margin.append(gaps)
        strict.append(counts)
        if (i+1) % 28 == 0:
            print('B V3 histories', i+1, flush=True)
    return snapshots, np.array(margin), np.array(strict), peak


def queues(panel, margin, strict, models):
    """Every rank and every address is fixed before the first high-res reply.

    Raw counts each extension once. Gap gives zero weight to lengths already
    proved by V3. At the exhaustive cap fully proved directions still pay.
    """
    ids, rgb = panel['ids'], panel['RGB']
    shape = (*ids.shape[:2], 2, 9)
    require(ids.shape == rgb.shape == (*shape[:2], 9) and np.isfinite(rgb).all()
            and margin.shape == strict.shape == shape[:-1] and np.isfinite(margin).all()
            and (strict >= 0).all() and np.array_equal(strict > 0, margin < -m.EPS),
            'invalid memory evidence')
    missing = strict == 0
    low = panel['low'].swapaxes(-1, -2)[..., 1:, :].astype(float)
    old = panel['old'].swapaxes(-1, -2)[..., 1:, :].astype(float)
    sources = dict(geometry=low, C16_RGB=low, old=old, fixed=np.ones(shape))
    for key in ('C24_H', 'C25', 'C26'):
        sources[key] = np.repeat(panel[key][..., None, :], 2, axis=-2)
    for key, fields in models.items():
        require(key not in sources and key != 'V3_margin' and '__' not in key, 'arm overlap')
        value = np.asarray(fields['value'], dtype=float)
        require(value.shape == shape and ((value >= 0) & (value <= 1)).all(), 'value probabilities')
        sources[key] = value

    names, sites, scores = [], [], []
    distance = np.broadcast_to(d.DX**2 + d.DY**2, ids.shape)
    for name, signal in sources.items():
        require(signal.shape == shape and np.isfinite(signal).all()
                and (signal >= 0).all(), 'invalid proposal')
        # Match C16's multi-length address rule: more supported lengths first,
        # then total coarse hits. Two 80x60 maps cannot outweigh a whole length.
        weight_per_length = signal
        if name in ('geometry', 'C16_RGB'):
            require((signal <= 80*60).all(), 'coarse frame count')
            weight_per_length = (signal > 0)*(2*80*60+1) + signal
        raw = weight_per_length.sum(-2)
        tie = -rgb if name == 'C16_RGB' else np.zeros_like(rgb)
        for mode in ('raw', 'gap'):
            weight = raw if mode == 'raw' else (weight_per_length*missing[..., None]).sum(-2)
            # Preserve the original choice when neither extension can add evidence.
            weight = np.where(missing.any(-1, keepdims=True), weight, raw)
            position = np.lexsort((ids, distance, tie, -weight), axis=-1)[..., 0]
            priority = weight.max(-1)
            if mode == 'gap':
                priority = np.where(missing.any(-1), priority, -1.)
            names.append(name+'__'+mode)
            scores.append(priority)
            sites.append(position)
    # Independent pure geometry queue. Smaller measured clearance first.
    nearest = np.where(missing, margin, np.inf).min(-1)
    scores.append(np.where(missing.any(-1), -nearest, -1.-abs(margin).max()))
    sites.append(sites[names.index('geometry__gap')])
    names.append('V3_margin__gap')
    score = np.stack(scores).reshape(len(names), -1)
    order = np.argsort(-score, axis=1, kind='stable')
    return dict(names=np.array(names), site=np.stack(sites), priority=score, order=order,
                ids=ids, margin=margin, strict=strict, RGB=rgb,
                **{'signal__'+k: v for k, v in sources.items()})


def query(snap, axis):
    return [snap.query('read_only', d.path(axis, l))['decision'] for l in d.LENGTHS]


def exchange(snap, axis, points, before, rule):
    """An ablation actually deletes the paid record. Rollback then restores the victim."""
    initial = snap.digest()
    updated, slot, blocked = m.retain(snap, points, axis, d.LENGTHS[0], rule)
    require(updated.surface.nbytes == snap.surface.nbytes and updated.free is snap.free
            and updated.index is snap.index, 'changed packed budget')
    removed = restored = updated
    written = evicted = None
    if slot is not None:
        new, old = updated.surface[slot], snap.surface[slot]
        require(new['t'] == 8 and new['pixel'] >= m.HIGH and (points == new).any(),
                'unpaid write')
        written, evicted = new.tolist(), old.tolist()
        records = np.delete(updated.surface, slot)
        records.flags.writeable = False
        removed = replace(updated, surface=records)
        records = np.insert(removed.surface, slot, old)
        records.flags.writeable = False
        restored = replace(removed, surface=records)
    after = query(updated, axis)
    ablated = query(removed, axis)
    rollback = query(restored, axis)
    require(restored.digest() == initial == snap.digest() and rollback == before,
            'rollback or candidate mutation')
    return dict(slot=slot, blocked=blocked, written=written, evicted=evicted,
                after=after, removed=ablated, restored=rollback)


def physical(out, source, snapshots, plan, bank):
    """Deduplicate computation across *paid* exhaustive arms only."""
    ids, sites = plan['ids'], plan['site']
    base = np.empty((*ids.shape[:2], 3), dtype='<U7')
    replies = {}
    with (out/'memory_physical.jsonl').open('x') as log:
        for i, (snap, axes, pose, packed) in enumerate(snapshots):
            name = f'{i:03d}.npz'
            old = source.numeric(name, ('dep', 'old', 'axes', 'loc'))['old']
            fresh = source.numeric('new'+name, ('fresh',))['fresh']
            for side, axis in enumerate(axes):
                before = query(snap, axis)
                base[i, side] = before
                require(np.array_equal(base[i, side, 1:] == 'REJECT', plan['strict'][i, side] > 0),
                        'surface / V3 disagreement')
                for pos in np.unique(sites[:, i, side]):
                    tile = int(ids[i, side, pos])
                    points = m.review(old, fresh, pose, tile)[0]
                    counts, states = [], []
                    for j, length in enumerate(d.LENGTHS):
                        reply = rays.compare(old, fresh, tile, pose, axis, length)
                        key = i, side, j, pos
                        n = int(d.support(points['p'], axis, length).sum())
                        require(n == reply['fresh'] == bank['counts'][key] and
                                bank['refuted'][key] == (reply['state'] == 'LOCAL_REFUTATION'),
                                'paid tile drift')
                        counts.append(n)
                        states.append(reply['state'])
                    entry = exchange(snap, axis, points, before, 'entry')
                    current = exchange(snap, axis, points, before, 'current')
                    new = (base[i, side] == 'PASS') & (np.array(counts) > 0)
                    # An incremental writer can suppress an entry with no new support.
                    # This uses paid geometry and the frozen surface state only.
                    incremental = bool(new.any() and entry['slot'] is not None)
                    decision = entry['after'] if incremental else before
                    require(decision == entry['after'], 'redundant write changed decision')
                    for result in (entry, current):
                        changed = (base[i, side] == 'PASS') & (np.array(result['after']) == 'REJECT')
                        require(not (changed & ~new).any() and
                                not (changed & (np.array(result['removed']) == 'REJECT')).any(),
                                'rejection not attributable to paid point')
                    row = dict(history=i, side=side, position=int(pos), tile=tile,
                               snapshot=snap.digest(), packed_bytes=packed, before=before,
                               counts=counts, states=states, entry=entry, current=current,
                               incremental_write=incremental)
                    replies[i, side, pos] = row
                    log.write(json.dumps(row, allow_nan=False, default=lambda x: x.tolist())+'\n')
    return base, replies


def ties(priority, benefit, cap):
    """One direction may correct zero, one or *two* distinct movements."""
    require(priority.shape == benefit.shape and priority.ndim == 1
            and 0 < cap <= len(priority) and np.isfinite(priority).all(), 'queue cap')
    cut = np.sort(priority)[-cap]
    above = priority > cut
    boundary = np.sort(benefit[priority == cut])
    sure = int(benefit[above].sum())
    k = cap-int(above.sum())
    return dict(n=len(boundary), k=k, expected=float(sure+k*boundary.mean()),
                low=sure+int(boundary[:k].sum()), high=sure+int(boundary[-k:].sum()))


def prefix_curves(plan, fixed, normal_lost):
    """Axis order: queue, nomination, one-based budget minus one, extension."""
    order = plan['order']

    def cumulative(x):
        return np.take(x, order, axis=1).swapaxes(0, 1).cumsum(axis=2, dtype=np.int16)

    return dict(names=plan['names'], fixed=cumulative(fixed), normal_lost=cumulative(normal_lost),
                fixed_directions=cumulative(fixed.any(-1)))


def unique_counts(selected):
    history = np.flatnonzero(selected)//2
    return dict(fixed_directions=len(history), fixed_histories=len(np.unique(history)),
                fixed_layouts=len(np.unique(history//7)), fixed_families=len(np.unique(history//28)))


def evaluate(out, plan, replies, base, truth, caps=CAPS):
    """Use fixed prefixes of each exhaustive one-purchase ledger, never re-rank."""
    names = plan['names'].tolist()
    y, b = truth.reshape(-1, 3), base.reshape(-1, 3)
    known = plan['strict'].reshape(-1, 2) > 0
    danger = y == 'PENETRATION'
    n = len(y)
    profiles, fixed, lost = {}, [], []
    with (out/'memory_requests.csv').open('x', newline='') as file:
        log = csv.writer(file, lineterminator='\n')
        log.writerow('arm rank priority history side position tile entry_write blocked '
                     'incremental_write proof_06 proof_08 truth_04 truth_06 truth_08 '
                     'paid_04 paid_06 paid_08 base_04 base_06 base_08 after_04 after_06 '
                     'after_08 removed_04 removed_06 removed_08'.split())
        for a, name in enumerate(names):
            rows = [replies[j//2, j%2, p] for j, p in enumerate(plan['site'][a].ravel())]
            paid = np.array([r['counts'] for r in rows])
            writes = np.array([r['entry']['slot'] is not None for r in rows])
            blocked = np.array([r['entry']['blocked'] is not None for r in rows])
            incremental = np.array([r['incremental_write'] for r in rows])
            entry = np.array([r['entry']['after'] for r in rows])
            current = np.array([r['current']['after'] for r in rows])
            removed = np.array([r['entry']['removed'] for r in rows])
            order, score = plan['order'][a], plan['priority'][a]
            for rank, j in enumerate(order, 1):
                row = rows[j]
                log.writerow([name, rank, score[j], j//2, j%2, row['position'], row['tile'],
                              int(writes[j]), int(blocked[j]), int(incremental[j]),
                              *known[j].astype(int), *y[j], *paid[j], *b[j], *entry[j], *removed[j]])
            added = (b == 'PASS') & (entry == 'REJECT')
            repaired = added & danger
            fixed.append(repaired[:, 1:])
            lost.append((added & ~danger)[:, 1:])
            profiles[name] = {}
            for cap in caps:
                mask = np.zeros(n, bool)
                mask[order[:cap]] = True
                after = np.where(mask[:, None], entry, b)
                short = np.where(mask[:, None], current, b)
                all_actions = d.counts(y, b, after)
                changed = mask[:, None] & added
                corrected = mask[:, None] & repaired[:, 1:]
                indices = np.flatnonzero(corrected.any(1))
                profiles[name][str(cap)] = dict(
                    calls=int(mask.sum()), pixels=int(mask.sum())*1024,
                    known_both=int((mask & known.all(1)).sum()),
                    known_one=int((mask & (known.sum(1) == 1)).sum()),
                    writes=int((mask & writes).sum()), blocked=int((mask & blocked).sum()),
                    duplicate_writes=int((mask & writes & ~incremental).sum()),
                    incremental_writes=int((mask & incremental).sum()),
                    no_paid_proof=int((mask & ~(paid > 0).any(1)).sum()),
                    lost_paid_proof=int((mask[:, None] & (b == 'PASS') & (paid > 0) & ~added).sum()),
                    fixed=int(corrected.sum()), fixed_by_length=corrected.sum(0).tolist(),
                    fixed_by_family=np.bincount(indices//56, weights=corrected.sum(1)[indices],
                                                minlength=6).astype(int).tolist(),
                    normal_lost=int((changed[:, 1:] & ~danger[:, 1:]).sum()),
                    removed_to_pass=int((changed & (removed == 'PASS')).sum()),
                    removed_to_unknown=int((changed & (removed == 'UNKNOWN')).sum()),
                    tie=ties(score, repaired[:, 1:].sum(1), cap),
                    all_actions=all_actions, current_only=d.counts(y, b, short),
                    **unique_counts(corrected.any(1)))
    fixed = np.stack(fixed)
    curves = prefix_curves(plan, fixed, np.stack(lost))
    with (out/'memory_cross.csv').open('x', newline='') as file:
        log = csv.writer(file, lineterminator='\n')
        log.writerow('queue site cap fixed_06 fixed_08 fixed_directions normal_lost '
                     'tie_n tie_k tie_expected tie_low tie_high'.split())
        for q, queue in enumerate(names):
            for s, site in enumerate(names):
                for cap in caps:
                    ix = q, s, cap-1
                    edge = ties(plan['priority'][q], fixed[s].sum(1), cap)
                    log.writerow([queue, site, cap, *curves['fixed'][ix],
                                  curves['fixed_directions'][ix], curves['normal_lost'][ix].sum(),
                                  edge['n'], edge['k'], edge['expected'], edge['low'], edge['high']])
    return profiles, curves


def run(out, root, cache, seg, labels, models):
    """Use E4.68-A receipts for C5; only the caller supplies learned .4 m value predictions."""
    from experiments.E4_68A_relation import replay as prior

    panel = observed(cache, seg, prior)
    ids = panel['ids']
    require(ids.shape == (d.N, 2, 9), 'C5 grid')
    source = d.Archive(root, 'panel')
    snapshots, margin, strict, peak = histories(source, ids)
    plan = queues(panel, margin, strict, models)
    files = {'memory_plan.npz': d.seal(out/'memory_plan.npz', plan)}
    info = m.check(seg, prior.SEG)
    bank = m._npz(seg/'physical.npz', info['physical'], ('ids', 'counts', 'refuted'))
    require(info['cache'] == prior.serve.s.CACHE and np.array_equal(ids, bank['ids']),
            'physical source')
    base, replies = physical(out, source, snapshots, plan, bank)
    files['memory_physical.jsonl'] = digest(out/'memory_physical.jsonl')

    meta = m.check(labels, m.PIN)
    target = m._npz(labels/'private.npz', meta['private'], ('base', 'truth', 'ids', 'event'))
    truth = target['truth']
    require(np.array_equal(base, target['base']) and np.array_equal(ids, target['ids'])
            and np.isin(base, ['PASS', 'REJECT']).all() and (base[..., 0] == 'PASS').all()
            and truth.shape == base.shape and np.isin(truth, d.Y).all(), 'C5 references')
    files['memory_reference.npz'] = d.seal(out/'memory_reference.npz', target)
    profiles, curves = evaluate(out, plan, replies, base, truth)
    files['memory_curves.npz'] = d.seal(out/'memory_curves.npz', curves)
    for name in ('memory_requests.csv', 'memory_cross.csv'):
        files[name] = digest(out/name)
    eligible = ((truth == 'PENETRATION') & (base == 'PASS'))[..., 1:]
    summary = dict(
        policies=profiles, V3=d.counts(truth, base, base), lengths=d.LENGTHS,
        available=dict(fixed=int(eligible.sum()), fixed_by_length=eligible.sum((0, 1)).tolist(),
                       **unique_counts(eligible.any(-1).ravel())),
        known_by_length=(strict > 0).sum((0, 1)).tolist(),
        known_both=int((strict > 0).all(-1).sum()),
        costs=dict(histories=len(snapshots), surface_sweeps=strict.size,
                   unique_audit_tiles=len(replies), extensions_per_tile=2, depth_pixels=1024,
                   peak_packed_bytes=peak, slot_bytes=m.SURF.itemsize),
        sources=dict(cache=prior.serve.s.CACHE, seg=prior.SEG, eval=prior.EVAL, labels=m.PIN,
                     panel=d.RUNS['panel'], script=digest(__file__)),
        scope='C5 development. Independent .4 m requests. Same tick 12, same pose, same direction. '
              'Re-read tick 8 only. No real future motion, environment update, expiry or online sharing. '
              'Packed V3 bytes exclude sensor archives, hidden tensors and audit copies.',
        scoring='Fixed counts .6/.8 movements. all_actions and current_only include .4. '
                'One exhaustive ledger per arm, each prefix pays once per direction. '
                'entry writes the earliest strict point. Incremental suppresses redundant writes. '
                'Deleting the paid point is separate from restoring the evicted record.',
        priorities='raw sums both extensions, gap sums only extensions without a strict V3 witness. '
                   'C24/C25/C26 repeat .4 site scores. Geometry ranks number of supported '
                   'extensions before coarse hit counts, C16_RGB '
                   'breaks ties by registered RGB. Old uses frame 4 counts. V3_margin orders '
                   'by least clearance without a witness. Queue ties use history then side.',
        curves='memory_curves.npz axes are queue, nomination, budget minus one, extension. '
               'fixed_directions collapses both lengths. Caps are alternative budgets.')
    return summary, files
