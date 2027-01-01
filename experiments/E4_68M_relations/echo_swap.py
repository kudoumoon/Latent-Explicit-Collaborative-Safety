"""M59. OUT DATA ADDRESS BANK TRANSFER DENSITY OWNER SITE CHALLENGE PREF.
Inference interventions on M58 with a frozen monotone three-seed readout.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from . import path_preference as pp
from .leverage import check, digest, load, seal, OWNER
from .signature_targets import save

hc = pp.hc
PREF = '50d97ebc5a494b1f80322c04e70ab25fb712597f15c3e20c0d18c623fe7db3b0'
N = 199


def bank_inputs(data, old, cache, loc, ch, pref):
    ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
    sub = {k: v[ids] for k, v in public.items()}
    view = hc.ae.ct.al.c.ray.estimate(dict(sub, valid=sub['z'] > 0))
    fold = cache['fold']
    check(all(np.array_equal(ids, z['ids']) for z in (cache, old, ch, pref))
          and np.array_equal(view.action, ch['action']) and np.array_equal(ids[:39], np.arange(39))
          and np.array_equal(fold[:39], loc['fold']) and np.array_equal(fold, old['fold'])
          and np.array_equal(fold, pref['fold']), 'identity')
    active = loc['masks_active']
    truth = hc.sc.gf.sc.cs.classify(active[:, None], loc['lower_m'], loc['upper_m'])
    table, hit, pointers, fields = pp.samples(cache, view, public, ids, active, ch)
    test = table[:, 1] == fold[table[:, 0]]
    check(np.array_equal(table[test], pref['table']) and
          np.array_equal(hit[test[:len(hit)]], pref['hit']) and
          np.array_equal(np.cumsum(test)[pointers]-1, pref['lookup']), 'M58 replay')
    return table, hit, fields, truth, test, pointers


def cell(points, k, width, stable):
    uv = points @ k.T
    coord = (uv[:, :2]/np.where(uv[:, 2:] > 0., uv[:, 2:], 1.)-6.)/12.
    if stable:
        centre = np.rint(coord)
        coord = np.where(np.abs(coord-centre) <= 64*np.finfo(float).eps*width, centre, coord)
    return np.floor(coord).astype(int)


def response(points, uv, depth):
    u, v = uv.T
    valid = ((points[:, 2] > 0) & (u >= 0) & (u+1 < depth.shape[1])
             & (v >= 0) & (v+1 < depth.shape[0]))
    x = np.where(valid, u, 0)[:, None]+np.array([0, 1, 0, 1])
    y = np.where(valid, v, 0)[:, None]+np.array([0, 0, 1, 1])
    z = depth[y, x]
    ok = valid & (z > 0).all(1)
    d = z-points[:, 2:3]
    return np.select([ok & (np.abs(d) <= .02).any(1), ok & (d > .02).all(1)], [1, -1], default=0)


def stable_echo(table, fields, view, public, ids, cache, pointers, ch):
    changes = np.zeros((2, 3), int)
    result = np.empty_like(fields[0])
    off = cache['hy_offset']
    mismatches = 0
    raw_count = 0
    begin = 0
    legacy, sites, fold = ch['replies'], ch['sites'], cache['fold']
    reverse = np.r_[3:-1:-1, 7:3:-1, 17:7:-1]
    held = np.empty_like(legacy)
    for slot, (i, f) in enumerate(cache['index']):
        where = np.where((table[:, 0] == i) & (table[:, 1] == f))[0]
        if not len(where):
            continue
        loc = table[where, 2]
        k = public['k'][ids[i]].astype(float)
        depth = public['z'][ids[i]].astype(float)
        check(np.array_equal(k[2], [0., 0., 1.]), 'axial depth')
        path = hc.history(view.point[i, loc], off[slot][:, loc].astype(float))
        clean = np.empty((2, 4, len(where), 18), np.int8)
        index = 0
        for j, (a, b) in enumerate(zip(hc.LAGS, hc.LAGS[1:])):
            ticks = hc.times(a, b)
            for lag, rev in zip(ticks, ticks[::-1]):
                q = (lag-a)/(b-a)
                lo, hi = path[:, j], path[:, j+1]
                xyz = (lo+q*(hi-lo)).reshape(-1, 3)
                uv = cell(xyz, k, np.array(depth.shape[:0:-1]), True)
                stale = ((1.-q)*lo+q*hi).reshape(-1, 3)
                grid = cell(stale, k, 52, False)
                unsnapped = cell(xyz, k, 52, False)
                vals = [response(z, g, depth[48-lag]) for z, g in
                        ((stale, grid), (xyz, unsnapped), (xyz, uv))]
                for pos, (l, r) in enumerate(((grid, unsnapped), (unsnapped, uv))):
                    changes[pos] += [(l != r).any(1).sum(), ((vals[pos] == 0) !=
                                     (vals[pos+1] == 0)).sum(), (vals[pos] != vals[pos+1]).sum()]
                check(np.array_equal(uv.reshape(4, -1, 2)[1],
                                     np.column_stack([loc % 52, loc//52])), 'camera index')
                for t, when in enumerate((lag, rev)):
                    clean[t, :, :, index] = response(xyz, uv, depth[48-when]).reshape(4, -1)
                index += 1
        check(np.array_equal(clean[0, 1], clean[1, 1][:, np.r_[3:-1:-1, 7:3:-1, 17:7:-1]]),
              'static path clock')
        result[where] = np.stack([(clean[..., a:b] == v).mean(-1)
                                  for a, b in ((0, 4), (4, 8), (8, 18))
                                  for v in (1, -1)], -1).transpose(2, 0, 1, 3).reshape(len(loc), 2, -1)
        if fold[i] == f:
            take = np.flatnonzero(sites[:, 0] == i)
            held[:, :, take] = clean[:, :, np.searchsorted(loc, sites[take, 1])]
            # Check every legacy static return against the unsnapped grid calculation.
            x = view.point[i, sites[take, 1]].astype(float)
            idx = 0
            for a, b in zip(hc.LAGS, hc.LAGS[1:]):
                ticks = hc.times(a, b)
                for lag, rev in zip(ticks, ticks[::-1]):
                    q = (lag-a)/(b-a)
                    qr = (rev-a)/(b-a)
                    p, r = (1-q)*x+q*x, (1-qr)*x+qr*x
                    u, v = (cell(z, k, depth.shape[-1], False) for z in (p, r))
                    first = response(p, u, depth[48-lag])
                    other = response(r, v, depth[48-lag])
                    check(np.array_equal(first, legacy[0, 1, take, idx]) and
                          np.array_equal(other, legacy[1, 1, take, reverse[idx]]), 'raw static')
                    raw_count += int((first != other).sum())
                    mismatches += int(((first != other) & (u == v).all(1)).sum())
                    idx += 1
        begin += len(where)
    check(begin == len(table) and np.array_equal(result[:, 0, 6:12], result[:, 1, 6:12]), 'invariant')
    return result, held, dict(transition=changes.tolist(), raw_mismatch=raw_count, same_cell=mismatches,
                              changed=(held != legacy).sum((2, 3)).tolist(),
                              static_feature_rows=int((fields[0][:, 0, 6:12] !=
                                                       fields[0][:, 1, 6:12]).any(1).sum()))


def learn(table, hit, fields, truth, test, pointers, pref, stable):
    h, k, p = table.T
    echo = fields[0]
    if stable:
        check(np.array_equal(echo[:, 0, 6:12], echo[:, 1, 6:12]), 'static echo invariant')
    values = {m: np.full((len(h), 4), np.nan) for m in ('echo', 'clock', 'refit')}
    fits, out = [], {}
    for f in range(4):
        train = np.where((k == f) & ~test)[0]
        infer = (k == f) & test
        labels = truth[h[train], :, p[train]]
        a, b, _ = pp.counts(hit[train], labels)
        c, s, w, log = pp.fit(echo[train, 1], h[train], a, b)
        fits.append(log)
        for tag, arr in zip(('center', 'scale', 'coef'), (c, s, w)):
            out[f'refit_{f}_{tag}'] = arr
        if stable:
            center, scale, coef, log = pp.fit(echo[train, 0], h[train], a, b)
            fits.append(log)
            for tag, arr in zip(('center', 'scale', 'coef'), (center, scale, coef)):
                out[f'echo_{f}_{tag}'] = arr
        for m, scores in values.items():
            if m != 'refit':
                c, s, w = ((out if stable else pref)[f'echo_{f}_{t}'] for t in ('center', 'scale', 'coef'))
            else:
                c, s, w = (out[f'refit_{f}_{t}'] for t in ('center', 'scale', 'coef'))
            x = echo[infer, int(m != 'echo')]
            scores[infer] = np.column_stack([np.ones(len(x)), (x-c)/s])@w.T
    if not stable:
        check(np.array_equal(values['echo'][test], pref['echo_scores']), 'M58 exact scores')
    scores = {m: a[pointers] for m, a in values.items()}
    shifted = scores['echo'].copy()
    for i in np.unique(h[pointers]):
        sel = h[pointers] == i
        shifted[sel] = np.roll(shifted[sel], sel.sum()//2, axis=0)
    scores['shift'] = shifted
    out['clock_changed'] = (echo[pointers, 0] != echo[pointers, 1]).any(1)
    return scores, fits, out


def preference(scores, back, events):
    choice = pp.choose(scores)
    drop = ~events[np.arange(len(back)), choice[back]]
    s = scores[back]
    margin = np.where(~events, s, -np.inf).max(1)-np.where(events, s, -np.inf).max(1)
    return choice, drop, margin


def match(history, available, reference, priority, margin, tie):
    check((reference <= available).all(), 'ineligible')
    idx = np.flatnonzero(available)
    order = idx[np.lexsort((tie[idx], -margin[idx], ~priority[idx], history[idx]))]
    _, begin, n = np.unique(history[order], return_index=True, return_counts=True)
    quota = np.bincount(history[reference], minlength=history.max()+1)
    chosen = np.zeros_like(reference)
    chosen[order] = np.arange(len(order))-np.repeat(begin, n) < quota[history[order]]
    check(np.array_equal(quota, np.bincount(history[chosen], minlength=len(quota))), 'quota')
    return chosen


def strata(sites, back, events):
    # Same history and same per-law withdrawal counts over all supported actions.
    stat = np.zeros((len(sites), 4), int)
    np.add.at(stat, back, ~events)
    _, group, size = np.unique(np.column_stack((sites[:, 0], stat)), axis=0,
                               return_inverse=True, return_counts=True)
    return group.ravel(), size


def sparse_reader(ch, old, ctx):
    _, kept, locked = hc.retained(old)
    pairs = ch['pairs']
    check(np.array_equal(np.argwhere(kept & ~locked), pairs), 'bank identity')
    h, a, p = pairs.T
    base = np.stack([(q[:, None]*(kept & locked)).max(-1) for q in ctx['source']])
    source = ctx['source'][:, h, p]
    fixed, extra, face = ctx['fixed'], ch['extra'], ctx['face']

    def read(drop):
        means = []
        for j, (w, b) in enumerate(ctx['law']):
            peak = base[j].copy()
            np.maximum.at(peak, (h, a), source[j]*~drop)
            means.append(expit(peak.astype(float)*w[:, None]+b[:, None]).astype(np.float32))
        risk = (fixed[None]+(1.-fixed[None])*np.stack(means).astype(float)).mean(0)
        return risk, (risk >= .5) | face | extra

    return read, source


def experiments(scores, out, ch, pref, old, ctx, stable):
    pairs, sites, back = ch['pairs'], ch['sites'], ch['back']
    events = ch['segments'].any(1).T
    hist = pairs[:, 0]
    pool = (~events).any(1)
    read, source = sparse_reader(ch, old, ctx)
    ref = preference(scores['echo'], back, events)[1] if stable else pref['echo_raw_drop']
    tie = np.random.default_rng(5901).permutation(len(hist))
    drops = dict(base=np.zeros_like(ref), pool=pool)
    for m, s in scores.items():
        pick, drop, margin = preference(s, back, events)
        out[m+'_pick'] = pick
        out[m+'_scores'] = s
        drops[m] = drop
        drops[m+'_matched'] = match(hist, pool, ref, drop, margin, tie)
    check(np.array_equal(ref, drops['echo']) and np.array_equal(ref, drops['echo_matched']),
          'reference mask')
    for j, m in enumerate(pp.LAWS[1:], 1):
        drops[m] = ~events[:, j]
    group = hist*34+pairs[:, 1]
    for m, score in [('votes', (~events).sum(1)), ('weak', -source.mean(0)),
                     ('small', -np.bincount(group)[group])]:
        drops[m] = match(hist, pool, ref, np.zeros_like(ref), score, tie)
    for m, drop in drops.items():
        out[m+'_drop'] = drop
        risk, alert = read(drop)
        out[m] = alert
        out[m+'_risk'] = risk
        if m in pp.LAWS or (m == 'echo' and not stable):
            key = m+'_raw'
            check(np.array_equal(pref[key], alert) and np.array_equal(pref[key+'_risk'], risk),
                  'readout '+m)
        check((out['pool'] <= alert).all() if 'pool' in out else m == 'base', 'envelope')
    g, count = strata(sites, back, events)
    order = np.argsort(g, kind='stable')
    out.update(pairs=pairs, sites=sites, back=back, ids=ch['ids'], strata=g)
    for name, seed in [('random', 5902), ('permute', 5903)]:
        rng = np.random.default_rng(seed)
        masks, alerts = [], []
        for _ in range(N):
            if name == 'random':
                r = rng.permutation(len(ref))
                drop = match(hist, pool, ref, np.zeros_like(ref), r, tie)
            else:
                ix = np.lexsort((rng.random(len(g)), g))
                choice = np.empty(len(g), int)
                choice[order] = out['echo_pick'][ix]
                drop = ~events[np.arange(len(back)), choice[back]]
                check(np.array_equal(np.bincount(hist[drop], minlength=162),
                                     np.bincount(hist[ref], minlength=162)), 'matched permute')
            alert = read(drop)[1]
            check((out['pool'] <= alert).all() and (alert <= out['base']).all(), 'random bounds')
            masks.append(np.packbits(drop))
            alerts.append(alert)
        out[name+'_bits'] = np.stack(masks)
        out[name] = np.stack(alerts)
    elig = np.bincount(hist[pool], minlength=162)
    quota = np.bincount(hist[ref], minlength=162)
    return dict(pool=int(pool.sum()), no_pool=int((elig == 0).sum()),
                none=int(((quota == 0) & (elig > 0)).sum()), all=int(((quota == elig) & (elig > 0)).sum()),
                mixed=int(((quota > 0) & (quota < elig)).sum()),
                multi=int((count[g] > 1).sum()), changed=int(out['clock_changed'].sum()),
                total=len(g), by_history=np.column_stack([ch['ids'], elig, quota]).tolist())


def assess(out, owner):
    panel = pp.score_panel(out, owner)
    y, t, link = owner['y'], owner['contact'], owner['linked']
    for mode, row in panel.items():
        row['remote_removed'] = hc.sc.counts(out['base'] & ~out[mode] & ~link[:, None], y, t)
        row['different'] = int((out['echo_drop'] != out[mode+'_drop']).sum())
    cases = []
    for i, a in zip(*np.where(out['base'] & ~out['echo'])):
        sel = (out['pairs'][:, :2] == [i, a]).all(1)
        back = out['back'][sel]
        cases.append([int(out['ids'][i]), int(a), int(sel.sum()), int(out['clock_changed'][back].sum()),
                      int((out['echo_pick'][back] != out['clock_pick'][back]).sum()),
                      int((out['echo_drop'][sel] != out['clock_drop'][sel]).sum()),
                      [m for m in panel if not out[m][i, a]],
                      *[int((~out[m][:, i, a]).sum()) for m in ('random', 'permute')]])
    random = {}
    for name in ('random', 'permute'):
        edits = np.unpackbits(out[name+'_bits'], axis=1, count=len(out['pairs'])).astype(bool)
        dist = (edits != out['echo_drop']).sum(1)
        random[name] = [[*hc.sc.counts(out['base'] & ~alarm, y, t), int(n)]
                        for alarm, n in zip(out[name], dist)]
    return dict(panel=panel, cases=cases, random=random)


def main(out, data, address, bank, transfer, density, owner, site, challenge, pref):
    torch.set_num_threads(3)
    with (load(out, address, hc.ADDRESS) as old, load(out, bank, hc.sc.gf.BANK) as cache,
          load(out, transfer, hc.ae.ct.PINS['fit']) as ref,
          pp.artifact(out, site, pp.SITE, 'sites.npz') as loc,
          pp.artifact(out, challenge, pp.CHALLENGE, 'predictions.npz') as ch,
          pp.artifact(out, pref, PREF, 'predictions.npz') as prev):
        inputs = bank_inputs(data, old, cache, loc, ch, prev)
        ctx = hc.ae.ct.sc.sw.context(out, ref, density, old)
        ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
        sub = {k: v[ids] for k, v in public.items()}
        view = hc.ae.ct.al.c.ray.estimate(dict(sub, valid=sub['z'] > 0))
        clean, held, audit = stable_echo(inputs[0], inputs[2], view, public, ids, cache,
                                         inputs[-1], ch)
        files, report, fits, coverage = {}, {}, {}, {}
        for stable, tag in enumerate(('legacy', 'stable')):
            if stable:
                inputs[2][0] = clean
            scores, fits[tag], z = learn(*inputs, prev, stable)
            coverage[tag] = experiments(scores, z, ch, prev, old, ctx, stable)
            if stable:
                z.update(clean=clean, held=held, table=inputs[0])
            name = tag+'.npz'
            files[name] = save(out, name, **z)
    with load(out, owner, OWNER) as o:
        for tag in ('legacy', 'stable'):
            with np.load(out/(tag+'.npz')) as record:
                report[tag] = assess(dict(record), o)
    seal(out, files=files, script=digest(Path(__file__)), address=hc.ADDRESS, bank=hc.sc.gf.BANK,
         owner=OWNER, transfer=hc.ae.ct.PINS['fit'], density=hc.ae.ct.al.transfer.PINS['density'],
         site=pp.SITE, challenge=pp.CHALLENGE, pref=PREF, fits=fits, coverage=coverage, audit=audit, **report,
         scope='Development only. Random rows: danger/free/contact removed, symmetric edit difference. '
         'Cases: id, action, support, changed inputs/picks/mask, removals, random and strata counts.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
