"""E4.68-A. Frozen C5 requests, paid-only replies and one-slot V3 replay.

The offline queues spend a shared budget. Each single-request gate is separate.
Only V3 or a paid strict witness can reject. A local miss cannot supply free space.
No candidate or hypothetical longer movement is committed to the history.
"""
from dataclasses import replace
import json

import numpy as np

from experiments.E4_67C11_value.intake import digest
from experiments.E4_67C25_response import rays
from experiments.E4_67C26_update import memory as m, serve
from wms.safemove import require

c, d = serve.c, m.d
SEG = '9f6b1228b34df1d46827c8fee4dc92e6621a2a65ded4b78244f7b3cecf13baba'
EVAL = '26b0e25169deb73ba32bd879868db4d8e1891c73ff9015288b743e0b8aa58cca'
EVAL_DIR = 'run_20261228_190910_850095'
CAPS = {'self': (28, 326), 'static': (4, 172, 204), 'post': (4, 172, 204)}
CENTER = 4


def controls(cache, seg):
    """Read only precomputed scores and observations, excluding the measurement bank."""
    meta = m.check(cache, serve.s.CACHE)
    keys = ('ids', 'base', 'low', 'RGB')
    require(digest(cache/'panel.npz') == meta['panel'], 'C5 cache')
    with np.load(cache/'panel.npz', allow_pickle=False) as f:
        panel = {k: f[k] for k in keys}
    folder = seg.parent/EVAL_DIR
    prior = m.check(folder, EVAL)
    require(prior['trained'] == SEG and prior['cache'] == serve.s.CACHE
            and prior['C24'] == c.C24 and prior['C25'] == serve.s.PIN
            and digest(folder/'scores.npz') == prior['scores'], 'C26 scores')
    models = {}
    with np.load(folder/'scores.npz', allow_pickle=False) as f:
        for name, key in [('C25', 'early'), ('C24_H', 'C24_H'), ('C26', 'prefix_none')]:
            score = f[key+'__chance']
            post = f[key+'__conditional'][..., CENTER, :]
            # C26 site scores are logits. C26 retains its published C25 probability gate.
            models[name] = dict(site=score, post_site=post, risk=f[key+'__risk'],
                                post_risk=f[key+'__after'][..., CENTER],
                                q=score, post_q=post, future=score)
    early = models['C25']
    models['C26'].update(q=early['q'], post_q=early['post_q'])
    for name, score in c.simple(panel).items():
        # Location controls use the same C25 risk and site-specific q.
        models[name] = dict(early, site=score, post_site=score, future=score)
    return panel, models


def plan(row, reference, stage, active, caps):
    """Only active requests bid. Static pays for the same center but drops its reply."""
    require(stage in CAPS and active.dtype == bool, 'stage')
    skip = stage != 'self'
    prefix = 'post_' if stage == 'post' else ''
    # In particular, never publish or rank a speculative posterior for a V3 reject
    # or a center hit. The trace gives -1 only where no decision was requested.
    target = row[prefix+'site'][active]
    valid = (np.arange(9) != CENTER) | (not skip)
    require(target.shape == (active.sum(), 9) and np.isfinite(target[:, valid]).all(),
            'nomination')
    site = np.full(active.shape, -1, dtype=np.int16)
    site[active] = np.where(valid, target, -np.inf).argmax(-1)
    risk, own, common = np.full((3, *active.shape), -1.)
    risk[active] = row[prefix+'risk'][active]
    own[active] = serve.pick(row[prefix+'q'][active], site[active])
    common[active] = serve.pick(reference['post_q' if skip else 'q'][active], site[active])
    for value in (risk, own, common):
        require(((value[active] >= 0) & (value[active] <= 1)).all(), 'invalid probability')
    masks = {k: active & v for k, v in serve.trigger(risk, own).items()}
    masks['C25_q'] = active & (common >= .5)
    priorities = dict(risk=risk, q=own)
    for key, signal in priorities.items():
        for cap in caps:
            masks[key+'_'+str(cap)] = serve.e.budget(signal, active, cap)
    return dict(site=site, risk=risk, q=own, C25_q=common), masks


def pay(active, site, bank):
    """One request, one length and one tile per active index. -1 means unissued."""
    require(site.shape == active.shape and site.dtype.kind in 'iu'
            and active.dtype == bool and ((0 <= site[active]) & (site[active] < 9)).all(),
            'invalid purchase')
    key = (*np.where(active), site[active])
    count, ref = bank['counts'][key], bank['refuted'][key]
    require(count.dtype.kind in 'iu' and ref.dtype == bool and ((count >= 0) & (count <= 1024)).all()
            and not (ref & (count > 0)).any(), 'invalid physical reply')
    paid = np.full((3, *site.shape), -1, dtype=np.int16)
    paid[0][active], paid[1][active], paid[2][active] = site[active], count, ref
    return paid


def schedules(models, stage, active):
    rows = {}
    for name, row in models.items():
        key = stage+'__'+name+'__'
        info, masks = plan(row, models['C25'], stage, active, CAPS[stage])
        rows.update({key+k: v for k, v in info.items()})
        rows.update({key+'buy_'+k: v for k, v in masks.items()})
    return rows


def charge(plans, base, bank, center):
    """Materialize all physical verdicts before looking at outcome labels."""
    receipts = {}
    for key, mask in plans.items():
        if '__buy_' not in key:
            continue
        prefix, rule = key.split('__buy_')
        first = prefix.startswith('self__')
        site = plans[prefix+'__site']
        allowed = base == 'PASS' if first else center[1] == 0
        require(not (mask & ~allowed).any() and (first or (site[mask] != CENTER).all()),
                'out-of-order purchase')
        paid = pay(mask, site, bank)
        hit = paid[1] > 0
        if not first:
            hit |= center[1] > 0
        label = prefix+'__'+rule
        receipts[label+'__paid'] = paid
        receipts[label+'__final'] = np.where(hit, 'REJECT', base)
    return receipts


def evaluate(plans, receipts, center, truth, base):
    danger = truth == 'PENETRATION'
    result = {}
    for key in receipts:
        if not key.endswith('__final'):
            continue
        stage, name, rule, _ = key.split('__')
        prefix = stage+'__'+name+'__'
        initial = stage == 'self'
        active = base == 'PASS' if initial else center[1] == 0
        fixed = 0 if initial else int((center[1] >= 0).sum())
        paid = receipts[prefix+rule+'__paid']
        final = receipts[key]
        variable = int((paid[0] >= 0).sum())
        rescued = (paid[1] > 0) & danger
        item = dict(d.counts(truth, base, final), variable=variable,
                    total=fixed+variable, pixels=1024*(fixed+variable),
                    variable_fixed=int(rescued.sum()), refuted=int((paid[2] == 1).sum()),
                    fixed_by_family=rescued.reshape(6, -1).sum(1).tolist(),
                    calls_by_length=(paid[0] >= 0).sum((0, 1)).tolist())
        if stage == 'post':
            other = receipts['static__'+name+'__'+rule+'__paid']
            diff = (plans[prefix+'site'] != plans['static__'+name+'__site']) & active
            item.update(changed=int(diff.sum()), changed_danger=int((diff & danger).sum()),
                        gained=int((rescued & (other[1] <= 0)).sum()),
                        lost=int((danger & (other[1] > 0) & ~rescued).sum()))
        if rule.startswith(('risk_', 'q_')):
            signal, cap = rule.split('_')
            # For ties use the separately paid 'always' arm, never a free response.
            possible = receipts[prefix+'always__paid'][1] > 0
            item['variable_fixed_ties'] = serve.tie_stats(
                plans[prefix+signal][active], (danger & possible)[active], int(cap))
        result.setdefault(stage, {}).setdefault(name, {})[rule] = item
    return result


def decisions(snap, axis):
    return [snap.query('read_only', d.path(axis, length))['decision'] for length in d.LENGTHS]


def exchange(snap, axis, points, rule):
    """Exchange a single SURF slot, then physically undo it and query again."""
    before = snap.digest()
    updated, victim, reason = m.retain(snap, points, axis, d.LENGTHS[0], rule)
    require(updated.surface.nbytes == snap.surface.nbytes and updated.free is snap.free
            and updated.index is snap.index, 'changed memory budget')
    after = decisions(updated, axis)
    written, evicted = None, None
    restored = updated
    if victim is not None:
        entry = updated.surface[victim]
        require(entry['t'] == 8 and entry['pixel'] >= m.HIGH, 'unregistered surface record')
        written = [entry['p'].tolist(), int(entry['t']), int(entry['pixel'])]
        records = updated.surface.copy()
        old = snap.surface[victim]
        evicted = [old['p'].tolist(), int(old['t']), int(old['pixel'])]
        records[victim] = old
        records.flags.writeable = False
        restored = replace(updated, surface=records)
    require(restored.digest() == snap.digest() == before, 'rollback or candidate mutation')
    return dict(victim=victim, blocked=reason, written=written, evicted=evicted,
                after=after, restored=decisions(restored, axis))


def memory_sites(models):
    """Equal cost per direction. The request is 0.4 m for both nominations."""
    orders = {}
    for name, row in models.items():
        for policy in ('site', 'future'):
            signal = row[policy][..., 0, :]
            require(signal.shape == (d.N, 2, 9) and np.isfinite(signal).all(), 'memory signal')
            orders[name+'__'+policy] = signal.argmax(-1)
    return orders


def physical(out, root, panel, orders, bank, receipts, center):
    """Independent sensor replay after purchase. Deduplicate only the audit computation."""
    source = d.Archive(root, 'panel')
    base, ids = panel['base'], panel['ids']
    used = np.zeros((*base.shape, 9), bool)
    for paid in [center]+[v for k, v in receipts.items() if k.endswith('__paid')]:
        issued = paid[0] >= 0
        used[(*np.where(issued), paid[0][issued])] = True
    memory = np.zeros_like(ids, bool)
    for order in orders.values():
        np.put_along_axis(memory, order[..., None], True, axis=-1)
    used |= memory[:, :, None, :]
    updates = {}
    peak = 0
    with (out/'replay_physical.jsonl').open('x') as log:
        for i in range(d.N):
            name = f'{i:03d}.npz'
            cam = source.numeric('numeric/'+name, ('rgb', 'camera_cv', 'K_rgb', 't_s'))
            obs = source.numeric(name, ('dep', 'old', 'axes', 'loc'))
            poses = cam['camera_cv']
            require(np.array_equal(poses[4], poses[8]) and np.array_equal(cam['K_rgb'], d.K)
                    and np.array_equal(cam['t_s'], np.arange(13)/24)
                    and np.array_equal(ids[i], np.stack([d.slate(x) for x in obs['loc']])),
                    'registration drift')
            snap, events = m.history(obs['dep'], poses @ np.diag([1., -1., -1., 1.]))
            peak = max(peak, max(int(e['payload']) for e in events))
            fresh = source.numeric('new'+name, ('fresh',))['fresh']
            for side, axis in enumerate(obs['axes']):
                original = decisions(snap, axis)
                require(original == base[i, side].tolist(), 'V3 drift')
                for a in np.flatnonzero(used[i, side].any(0)):
                    tile = int(ids[i, side, a])
                    row = dict(history=i, side=side, position=int(a), tile=tile, before=original,
                               snapshot=snap.digest(), packed_bytes=int(events[-1]['payload']), checks={})
                    if memory[i, side, a]:
                        points = m.review(obs['old'], fresh, poses[8], tile)[0]
                        row['memory'] = {k: exchange(snap, axis, points, k) for k in ('current', 'entry')}
                        for r in row['memory'].values():
                            require(r['restored'] == original, 'restore drift')
                        updates[i, side, a] = row['memory']
                    for j in np.flatnonzero(used[i, side, :, a]):
                        reply = rays.compare(obs['old'], fresh, tile, poses[8], axis, d.LENGTHS[j])
                        idx = i, side, j, a
                        require(bank['counts'][idx] == reply['fresh'] and
                                bank['refuted'][idx] == (reply['state'] == 'LOCAL_REFUTATION'),
                                'physical reply drift')
                        row['checks'][str(j)] = dict(state=reply['state'],
                                                    **{k: int(reply[k]) for k in rays.FIELDS})
                    log.write(json.dumps(row, allow_nan=False)+'\n')
            if (i+1) % 28 == 0:
                print('C5 histories verified', i+1, flush=True)
    return updates, peak


def memory_score(orders, updates, truth, base, counts):
    result = {}
    for key, order in orders.items():
        name, policy = key.split('__')
        rows = [updates[i, s, order[i, s]] for i, s in np.ndindex(order.shape)]
        support = serve.pick(counts, np.broadcast_to(order[..., None], base.shape)) > 0
        item = dict(purchases=len(rows), pixels=1024*len(rows),
                    changed=int((order != orders[name+'__site']).sum()))
        for rule in ('current', 'entry'):
            after = np.asarray([r[rule]['after'] for r in rows]).reshape(base.shape)
            blocked = sum(r[rule]['blocked'] is not None for r in rows)
            written = sum(r[rule]['written'] is not None for r in rows)
            changed = (base == 'PASS') & (after == 'REJECT')
            require(not (changed & ~support).any(), 'unpaid memory witness')
            results = [d.counts(truth[..., j], base[..., j], after[..., j]) for j in range(3)]
            item[rule] = dict(writes=written, blocked=blocked, lengths=results,
                              lost_proof=((base == 'PASS') & support & ~changed).sum((0, 1)).tolist())
        result.setdefault(name, {})[policy] = item
    return result


def run(out, base, models, cache, seg, labels, update=None):
    """Return JSON-compatible results and a ledger of relative files with SHA-256."""
    panel, old = controls(cache, seg)
    require(not set(models).intersection(old), 'duplicate control')
    all_models = dict(old, **models)
    start, ids = panel['base'], panel['ids']
    require(start.shape == c.SHAPE and (start == 'PASS').sum() == 640
            and (start[..., 0] == 'PASS').all() and np.isin(start, ['PASS', 'REJECT']).all(),
            'frozen C5 base')
    files = {}

    def seal(name, x):
        files[name] = d.seal(out/name, x)

    orders = memory_sites(all_models)
    plans = schedules(all_models, 'self', start == 'PASS')
    first = np.where(start == 'PASS', CENTER, -1)
    seal('replay_first.npz', dict(plans, ids=ids, base=start, center=first,
                                  **{'memory__'+k: v for k, v in orders.items()}))
    info = m.check(seg, SEG)
    bank = m._npz(seg/'physical.npz', info['physical'], ('ids', 'counts', 'refuted'))
    require(info['cache'] == serve.s.CACHE and np.array_equal(bank['ids'], ids),
            'C5 measurements')
    center = pay(first >= 0, first, bank)
    active = center[1] == 0
    require(active.sum() == 616, 'frozen center trial')
    if update is not None:
        # Each active request sees refutations only through its own prefix.
        allowed_prefix = np.logical_or.accumulate(active[..., ::-1], axis=-1)[..., ::-1]
        flags = allowed_prefix & bank['refuted'][..., CENTER]
        for name, fields in update(flags).items():
            require(name in models and set(fields) == {'post_risk', 'post_site', 'post_q'},
                    'post fields')
            all_models[name] = dict(models[name], **fields)
    extra = schedules(all_models, 'static', active) | schedules(all_models, 'post', active)
    seal('replay_second.npz', dict(extra, center=center))
    plans.update(extra)
    receipts = charge(plans, start, bank, center)
    seal('replay_paid.npz', receipts)
    updates, peak = physical(out, base, panel, orders, bank, receipts, center)
    files['replay_physical.jsonl'] = digest(out/'replay_physical.jsonl')

    # Independent outcomes enter after every policy, physical response and rollback is sealed.
    meta = m.check(labels, m.PIN)
    target = m._npz(labels/'private.npz', meta['private'], ('base', 'truth', 'ids', 'event'))
    truth = target['truth']
    require(np.array_equal(target['base'], start) and np.array_equal(ids, target['ids'])
            and truth.shape == start.shape and np.isin(truth, d.Y).all(), 'C5 reference')
    seal('replay_reference.npz', target)
    report = dict(V3=d.counts(truth, start, start),
                  center=d.counts(truth, start, np.where(center[1] > 0, 'REJECT', start)),
                  gates=evaluate(plans, receipts, center, truth, start),
                  memory=memory_score(orders, updates, truth, start, bank['counts']),
                  peak_packed_bytes=peak, slot_bytes=m.SURF.itemsize, lengths=d.LENGTHS,
                  scope='C5 development. Separate self and paid-center requests. Static ignores '
                        'the center reply except for stopping and exclusion. C25_q always uses '
                        'C25 conditional q after a paid center. Controls reuse first nomination '
                        'for future. Geometry, C16_RGB and fixed use C25 risk and q. C26 uses '
                        'C25 q. C24_H post-risk uses the C25 formula. No actual movement.',
                  traces='Paid arrays contain position, strict count, refutation flag. '
                         '-1 means unissued. Queues break ties in history, side, length order.',
                  sources=dict(cache=serve.s.CACHE, seg=SEG, eval=EVAL, labels=m.PIN,
                               panel=d.RUNS['panel'], script=digest(__file__)))
    return report, files
