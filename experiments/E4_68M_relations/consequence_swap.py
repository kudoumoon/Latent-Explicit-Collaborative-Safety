"""M34. OUT TRAIN SCORE DATA PANEL OWNER TRANSFER DENSITY SITE. Frozen local input swaps."""
import json
from pathlib import Path
import sys

import numpy as np

from . import consequence as c, consequence_score as score, relative_events as ev
from .leverage import load, check, digest, pinned, seal, OWNER, SEEDS
from .signature_targets import save

TRAIN = '31fa2ed515e737f2b7f03d33efb3cc2e38b2ec2490d960d555ed25d9074646d0'
SCORE = '6807c74a40f27f77a648ad0854a9f8a04942ea28e89a4abb7d648b401768664a'
PANEL = 'dfdcac39b66fa523b78141ed39c548049fdb4949c5399c61c37cd370670e1418'


def blocks(out, train, data, panel, z, frozen, o):
    ids, x = c.ir.public_inputs(data)
    check(np.array_equal(ids, panel['ids']) and np.array_equal(ids, frozen['ids'])
          and np.array_equal(panel['fold'], o['fold']) and np.array_equal(z['fold'], o['fold']),
          'panel')
    fold = o['fold']
    group = panel['group']
    x = {k: v[ids] for k, v in x.items()}
    for col, val in x.items():
        if col in ('z', 'pose', 'rgb'):
            val = val[:, 48]
        check(all(np.array_equal(sub, np.broadcast_to(sub[0], sub.shape))
                  for g in np.unique(group) for sub in [val[group == g]]), 'alignment '+col)
    geom, p, height, plane, a, _ = c.layout(x)
    full = z['local']
    base = np.empty_like(full)
    pins = json.loads((train/'done.json').read_bytes())['files']
    for k in range(4):
        name = f'weights_{k}.npz'
        check(digest(train/name) == pins[name], 'weights')
        with np.load(train/name) as w:
            mu, scale = w['local_mean_0'], w['local_scale_0']
            coef = w['local_coef'][:len(mu)+1]
            for i in np.flatnonzero(fold == k):
                base[i] = c.design([geom[i]], [(mu, scale)]) @ coef @ plane[i]*c.R
    check(np.isfinite(base).all() and np.array_equal(frozen['action'], a), 'projection')
    return dict(p=p, height=height, action=a, valid=frozen['valid'], group=group,
                full=full, geometry=base, hidden=full-base)


def context(out, ref, density, o):
    check(pinned(out, density) == score.transfer.PINS['density'], 'density')
    ids = o['ids']
    info = json.loads((density/'done.json').read_bytes())
    laws = [score.sh.read_law(density, info, f'hy_{s}', ref['fold']) for s in SEEDS]
    return dict(source=np.stack([ref[f'source_{s}'][ids] for s in SEEDS]),
                law=[(w[ids], b[ids]) for w, b in laws], fixed=ref['fixed_prob'][ids],
                face=ref['hy__hit'][ids].any(-1))


def assess(r, ctx, x, a, velocity):
    # Only one action per edited row. This is the identical sweep as M33.
    u = r['action'][x, a]
    rel = u[:, None]-velocity
    s = (rel*rel).sum(-1)
    t = np.divide((r['p'][x]*rel).sum(-1), s, out=np.zeros_like(s), where=s > 0.).clip(0., 1.)
    gap = np.sqrt(((r['p'][x]-t[..., None]*rel)**2).sum(-1)+r['height'][x]**2)-c.R
    bits = (gap < -.001) & r['valid'][x]
    laws = [(w[x], b[x]) for w, b in ctx['law']]
    prob, alarm = score.estimate([bits[:, None]]*len(SEEDS), ctx['source'][:, x], laws,
                                  ctx['fixed'][x, a, None], ctx['face'][x, a, None])
    return np.stack([prob[:, 0], alarm[:, 0]], axis=-1), bits


def changes(r, x, y, actor=None):
    h = r['hidden'][y]-r['hidden'][x]
    g = r['geometry'][y]-r['geometry'][x]
    yield 'original', np.zeros_like(h)
    yield 'hidden', h
    yield 'geometry', g
    yield 'both', g+h
    yield 'mean', np.broadcast_to(h.mean(1, keepdims=True), h.shape)
    shifted = np.roll(h.reshape(-1, 30, 52, 3), 26, axis=2)
    yield 'shift', shifted.reshape(h.shape)
    if actor is not None:
        pooled, rotated = np.zeros_like(h), np.zeros_like(h)
        for i, row in enumerate(actor):
            check(row.any(), 'missing active component')
            pooled[i, row] = h[i, row].mean(0)
            rotated[i, row] = np.roll(h[i, row], int(row.sum()//2), axis=0)
        yield 'part_mean', pooled
        yield 'part_roll', rotated


def describe(before, after, keep):
    pre, post = before[keep], after[keep]
    old, new = pre[:, :, 1].astype(bool), post[:, :, 1].astype(bool)
    d = lambda z: z[:, 0, 0]-z[:, 1, 0]
    both = old[:, 0] & ~old[:, 1]
    return dict(n=len(old), lost=(old & ~new).sum(0).tolist(), gained=(~old & new).sum(0).tolist(),
                originally_both=int(both.sum()), flip=int((both & ~new[:, 0] & new[:, 1]).sum()),
                right=int((d(post) > 0.).sum()), ties=int((d(post) == 0.).sum()),
                drop=float((d(pre)-d(post)).mean()) if len(pre) else None,
                after_both=int((new[:, 0] & ~new[:, 1]).sum()))


def paired(r, ctx, rows, frozen, actor=None, regions=None):
    i, j, a = rows
    def generate(x, y):
        out = {}
        raw = r['full'][x]
        baseline, bits = assess(r, ctx, x, a, raw)
        check(np.array_equal(baseline[:, 1], frozen['hy_local'][x, a])
              and np.allclose(baseline[:, 0], frozen['hy_local_risk'][x, a], atol=1.e-12, rtol=0),
              'original replay')
        for arm, delta in changes(r, x, y, actor):
            if regions is not None:
                if arm in ('shift', 'mean'):
                    continue
                edits = {k+'_'+arm: m[..., None]*delta for k, m in regions.items()}
            else:
                edits = {arm: delta}
            for key, inc in edits.items():
                score_out, new = assess(r, ctx, x, a, raw+inc)
                out[key] = np.column_stack([score_out, (bits & ~new).sum(1), (~bits & new).sum(1)])
        return out
    left, right = generate(i, j), generate(j, i)
    return {k: np.stack([left[k], right[k]], 1) for k in left}


def other_actions(r, ctx, swaps, frozen, labels, data):
    x, y, _ = swaps
    pairs = np.unique(np.sort(np.column_stack([x, y]), axis=1), axis=0)
    a, b = pairs.T
    reports = {}
    for state, target in [('legal', ~labels['danger']), ('danger', labels['danger'])]:
        u, acts = np.where(target[a] & target[b])
        rows = (a[u], b[u], acts)
        check(len(u), 'stable contrast')
        reports[state] = {}
        data[state+'_keys'] = np.stack(rows, 1)
        for start in range(0, len(u), 256):
            q = tuple(z[start:start+256] for z in rows)
            delta = paired(r, ctx, q, frozen)
            for key, p in delta.items():
                data.setdefault(state+'_'+key, []).append(p)
        for key in delta:
            z = np.concatenate(data[state+'_'+key])
            data[state+'_'+key] = z
            before = data[state+'_original']
            reports[state][key] = dict(n=len(u), changed=int((z[..., 1] != before[..., 1]).sum()),
                                       lost=int((z[..., 1] < before[..., 1]).sum()),
                                       gained=int((z[..., 1] > before[..., 1]).sum()))
    return reports


def main(out, train, frozen, data, panel, owner, reference, density, site):
    data_rows = {}
    with load(out, train, TRAIN) as z, load(out, frozen, SCORE) as f, load(out, panel, PANEL) as t, \
            load(out, owner, OWNER) as o, load(out, reference, c.ir.PINS['fit']) as ref:
        ids, fold, linked, _, labels, action, _ = ev.judge.align(t, o)
        r = blocks(out, train, data, t, z, f, o)
        ctx = context(out, ref, density, o)
        group, comp = r['group'], o['component']
        x, y, a, ok = ev.pairs(group, comp, fold, linked, action, labels)
        rows = (x[ok], y[ok], a[ok])
        check(len(rows[0]) == 349 and np.array_equal(ids[:39], np.arange(39)), 'panel size')
        result = paired(r, ctx, rows, f)
        data_rows.update(ids=ids, pairs=np.stack(rows, 1), **result)
        first, _, acts = rows
        parts = dict(all=first >= 0, original=acts == 0, remote=~linked[first],
                     f3=first < 39, remote_original=(acts == 0) & ~linked[first])
        parts.update({'comp'+str(j): comp[first] == j for j in np.unique(comp[first])})
        groups = {name: {k: describe(result['original'], v, keep)
                         for k, v in result.items()} for name, keep in parts.items()}
        stable = other_actions(r, ctx, rows, f, labels, data_rows)
        check(pinned(out, site) == c.SITE and digest(site/'sites.npz') ==
              json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'labels')
        with np.load(site/'sites.npz') as loc:
            i, act, j, b = loc['swap'].T
            mm = loc['masks_active']
            check(np.array_equal(mm[i], mm[j]) and np.array_equal(act, b)
                  and np.array_equal(group[i], group[j]) and np.array_equal(fold[i], fold[j]),
                  'matched centres')
            pos = loc['upper_m'][i, act] < -.001
            neg = loc['lower_m'][i, act] > .001
            flip = pos & (loc['lower_m'][j, act] > .001)
            zones = dict(positive=pos, negative=neg, flip=flip, object=mm[i])
            edits = paired(r, ctx, (i, j, act), f, mm[i], zones)
            old = json.loads((frozen/'done.json').read_bytes())['exchanges']['local']
            for name, region in [('positive', 'penetrating'), ('negative', 'separated')]:
                for col, side in enumerate(['dangerous_history', 'legal_history']):
                    raw = np.array(old[region]['original_pair_'+side]['per_case'])
                    check(np.array_equal(raw[:, [1, 3]], edits[name+'_both'][:, col, :2]),
                          'M33 archived replay')
            data_rows['f3_pairs'] = np.stack([i, j, act], -1)
            data_rows.update({'f3_'+key: val for key, val in edits.items()})
            views = {}
            for name, mask in zones.items():
                section = dict(sites=int(mask.sum()), supported=int(mask.any(1).sum()))
                for k, val in edits.items():
                    if k.startswith(name+'_'):
                        section[k[len(name)+1:]] = describe(edits[name+'_original'], val, i >= 0)
                views[name] = section
    file_hash = save(out, 'cases.npz', **data_rows)
    seal(out, script=digest(Path(__file__)), files={'cases.npz': file_hash}, train=TRAIN,
         score=SCORE, data=c.ir.tr.wide.DATA, owner=OWNER, panel=PANEL, site=c.SITE,
         density=score.transfer.PINS['density'], reference=c.ir.PINS['fit'],
         groups=groups, stable=stable, sites=views,
         scope='Development swaps. Left history dangerous, right legal. Scores are frozen. '
               'Histories overlap across pairs. No geometry or action is updated.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
