"""C16-F. Same-layout slot exchanges with recipient-fixed queries and witnesses."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump, fingerprint
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from . import controlled as d

CONTROL = 'd9ec66d54d9f6cad4f2d7c0eb9574b1d032f9f2dd699f4c7c98f3a170a3943a9'
BUDGETS = ('wide', 'both')
RGB = ('rgb_delta', 'rgb_arrival', 'rgb_fg', 'rgb_contrast', 'rgb_edge')
SOURCES = ('H', 'Z')
SWAPS = ('old', 'review', 'both')
OFFSETS = range(1, 7)
EXTRA = RGB + ('shift_Z',) + tuple(
    f'{key}_{tag}' for key in SOURCES
    for tag in ('old_self', 'review_self', *(f'{s}_{k}' for s in SWAPS for k in OFFSETS)))
METHODS = d.METHODS + EXTRA


def color_scores(pair, mask):
    """Native pixels. Split each horizontal/vertical RGB edge between its endpoints."""
    require(pair.shape == (2, 96, 96, 3) and pair.dtype == np.uint8
            and mask.shape == (96, 96) and mask.dtype == bool
            and mask.any() and not mask.all(), 'old foreground/background support')
    old, now = pair.astype(float)
    delta = np.abs(now-old).sum(-1)
    fg = ((now-old[mask].mean(0))**2).sum(-1)
    bg = ((now-old[~mask].mean(0))**2).sum(-1)
    edge = np.zeros_like(delta)
    for axis in (0, 1):
        diff = np.abs(np.diff(now, axis=axis)).sum(-1)/2
        a = edge.swapaxes(axis, 0)
        a[:-1] += diff.swapaxes(axis, 0)
        a[1:] += diff.swapaxes(axis, 0)
    images = np.stack((delta, delta*~mask, -fg, fg < bg, edge))
    return images.reshape(len(RGB), 3, 32, 3, 32).mean((2, 4)).reshape(len(RGB), 9)


def window(cam, obs, side, h, z):
    poses, axis = cam['camera_cv'], obs['axes'][side]
    ids = d.slate(obs['loc'][side])
    y, x = divmod(int(ids[0]), 26)
    v, u = np.indices((96, 96))
    v, u = v+32*y, u+32*x
    xyz = d.unproject(u, v, obs['old'][v, u], poses[4])
    mask = d.support(xyz, axis, d.LENGTHS[-1]).reshape(96, 96)
    require(mask[32:64, 32:64].any(), 'missing anchor')
    colors = cam['rgb'][np.array([4, 8])[:, None, None], v, u]
    region = np.s_[:, 2*y:2*y+6, 2*x:2*x+6]
    return dict(ids=ids, coarse=d.coarse(obs['dep'][8:], poses[8:], axis, ids),
                affinity=d.affinities(obs['old'], poses[4], axis, ids, cam['rgb'][[4, 8]], h, z),
                weights=mask.reshape(6, 16, 6, 16).mean((1, 3)), rgb=color_scores(colors, mask),
                H=h[region].copy(), Z=z[region].copy())


def record(row, cam, obs, h, z, entry):
    """No labels, alternative high-resolution depths or event codes in the planner."""
    ref = d.plan(row, cam, obs, h, z)
    prefix = hashlib.sha256(cam['rgb'][:5].tobytes()).hexdigest()
    require(entry['prefix'] == prefix and len(set(obs['loc'])) == 2, 'input prefix')
    common = fingerprint(dict(rgb=cam['rgb'][:7], depth=obs['dep'][:7], old=obs['old'],
                              loc=obs['loc'], axes=obs['axes'], poses=cam['camera_cv'],
                              K=cam['K_rgb'], time=cam['t_s']))
    return dict(side=ref['side'], base=ref['base'], gaps=ref['gaps'], axes=obs['axes'],
                pose=ref['pose'], prefix=prefix, common=common,
                z_old=fingerprint(dict(z=z[0])), windows=[window(cam, obs, s, h, z) for s in (0, 1)])


def exchange(weights, pair, donors):
    """Scores for two single-slot tests and each distinct nonidentity cyclic offset."""
    old, review = pair
    require(len(donors) == 6, 'six donors')
    pairs = [(old, old), (review, review)]
    pairs.extend((v[0], review) for v in donors)
    pairs.extend((old, v[1]) for v in donors)
    pairs.extend(donors)
    return np.stack([d.template(weights, np.stack(v)) for v in pairs])


def propose(w, donors, lengths):
    """All branches share recipient weights, coarse support and tie breaking."""
    ids, hits, aff = w['ids'], w['coarse'], w['affinity']
    original = d.select(ids, hits, lengths, aff)
    extra = [*w['rgb'], np.roll(aff[1].reshape(3, 3), 1, axis=1).ravel()]
    changed = []
    for key in SOURCES:
        slots = np.stack([item[key] for item in donors])
        changed.append((slots != w[key]).any((2, 3, 4)))
        extra.extend(exchange(w['weights'], w[key], slots))
    scores = np.stack(extra)
    require(scores.shape == (len(EXTRA), 9) and np.isfinite(scores).all(), 'visual evidence')
    support = hits[0][:, lengths]
    order = np.lexsort(np.broadcast_arrays(ids, d.DX**2+d.DY**2, -scores, -support.sum(1),
                                          -(support > 0).sum(1)), axis=-1)
    picks = np.r_[original, ids[order[:, 0]]]
    changed = np.stack(changed)
    require(not changed[1, :, 0].any(), 'nonidentical local Z early slot')
    for k in OFFSETS:
        for swap, target, name in [('old', aff[1], 'Z'), ('both', scores[EXTRA.index(
                f'Z_review_{k}')], f'Z_review_{k}')]:
            tag = f'Z_{swap}_{k}'
            require(np.array_equal(scores[EXTRA.index(tag)], target)
                    and picks[METHODS.index(tag)] == picks[METHODS.index(name)], 'Z identity')
    return picks, scores, changed


def plan_group(records, start):
    for key in ('prefix', 'common', 'z_old'):
        require(len(records) == 7 and len({r[key] for r in records}) == 1, 'incompatible '+key)
    for i, r in enumerate(records):
        indices = (i+np.array(OFFSETS)) % 7
        picks, scores, changed = [], [], []
        for side in (r['side'], 0, 1):
            lengths = r['base'][side] == 'PASS' if not picks else np.ones(3, bool)
            donors = [records[j]['windows'][side] for j in indices]
            p, v, c = propose(r['windows'][side], donors, lengths)
            picks.append(p)
            if len(picks) > 1:
                scores.append(v)
                changed.append(c)
        row = {k: v for k, v in r.items() if k != 'windows'}
        for key in ('ids', 'coarse', 'affinity', 'weights'):
            row[key] = np.stack([w[key] for w in r['windows']])
        yield dict(**row, donors=start+indices, picks=np.stack(picks), scores=np.stack(scores),
                   changed=np.stack(changed))


def blind(panel, geo, hy):
    from experiments.E4_67C5_value.signals import tensor
    entries = json.loads(panel.read('index.json'))
    images = json.loads(hy.read('index.json'))
    states = json.loads(geo.read('features.json'))
    require(len(entries) == len(states) == len(images['records']) == d.N
            and images['source'] == panel.pins['index.json']
            and json.loads(geo.read('index.json'))['features'] == geo.pins['features.json']
            and len({e['prefix'] for e in entries}) == 24, 'C5 registration')
    plans = []
    for start in range(0, d.N, 7):
        group = []
        for i in range(start, start+7):
            name, rec = f'{i:03d}.npz', images['records'][i]
            require(entries[i]['file'] == panel.pins['numeric/'+name]
                    and rec['file'] == hy.pins[f'{i:03d}.pt']
                    and rec['zfile'] == hy.pins[f'z{i:03d}.pt']
                    and rec['prefix'] == hy.pins[f'prefix{start//7:03d}.pt']
                    and rec['zmax'] == rec['zrel'] == 0, 'C5 feature and prefix pins')
            cam = panel.numeric('numeric/'+name, ('rgb', 'camera_cv', 'K_rgb', 't_s'))
            obs = panel.numeric(name, ('dep', 'old', 'axes', 'loc'))
            h = tensor(hy.folder/f'{i:03d}.pt', rec['file'], (4, 30, 52, 2048))
            z = tensor(hy.folder/f'z{i:03d}.pt', rec['zfile'], (1, 32, 4, 30, 52))
            group.append(record(states[i], cam, obs, h[1:3].float().numpy(),
                                z[0, :, 1:3].permute(1, 2, 3, 0).float().numpy(), entries[i]))
        plans.extend(plan_group(group, start))
    return {k: np.stack([item[k] for item in plans]) for k in plans[0]}


def reread(panel, a):
    """Query index 0 is wide. Indices 1 and 2 are the two independent sides of both."""
    from experiments.E4_67C4_safety.witness import read_tile
    shape = (len(a['side']), 3, len(METHODS), 3)
    counts, gap, pixel = np.empty(shape, int), np.empty(shape), np.empty(shape, int)
    witness = np.zeros((shape[0], 2, len(METHODS), 2, 3), bool)
    require(a['picks'].shape == shape[:-1], 'request count')
    for i, wide in enumerate(a['side']):
        image = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
        require(image.shape == (480, 832), 'depth grid')
        for q, s in enumerate((wide, 0, 1)):
            ids, picks = a['ids'][i, s], a['picks'][i, q]
            require(np.array_equal(ids, d.slate(ids[4])) and np.isin(picks, ids).all()
                    and picks[0] == ids[4], 'unregistered request')
            for j, address in enumerate(picks):
                y, x = divmod(int(address), 26)
                tile = image[y*32:y*32+32, x*32:x*32+32]
                require(np.isfinite(tile).all() and tile.min() > 0, 'invalid observation')
                r = read_tile(image, address, a['pose'][i], a['axes'][i, s])
                counts[i, q, j], gap[i, q, j], pixel[i, q, j] = r['count'], r['gap'], r['pixel']
            witness[i, int(q > 0), :, s] = counts[i, q] > 0
    require(np.array_equal(counts > 0, gap < -d.EPS), 'strict penetration')
    verdict = np.where(witness, 'REJECT', a['base'][:, None, None])
    return dict(count=counts, gap=gap, pixel=pixel, witness=witness, verdict=verdict)


def verify(control, pin, raw):
    """Open D's original data only after all verdicts are frozen."""
    require(pin == CONTROL and (control/'exit').read_text().strip() == '0', 'D provenance')
    receipt = json.loads(_checked(control/'done.json', pin))
    require(receipt['script'] == digest(d.__file__)
            and receipt['parents'] == {k: list(v) for k, v in d.RUNS.items()}, 'D code or inputs')
    ix = np.arange(d.N), raw['side']
    first = slice(len(d.METHODS))
    fields = {k: raw[k] for k in ('side', 'base', 'gaps', 'pose', 'truth', 'event', 'group')}
    fields.update({k: raw[k][ix] for k in ('ids', 'coarse', 'affinity')})
    fields.update({k: raw[k][:, 0, first] for k in ('picks', 'count', 'gap', 'pixel', 'verdict')})
    fields.update(axis=raw['axes'][ix], methods=np.array(d.METHODS))
    prior = _npz(control/'private.npz', receipt['private'], fields)
    for key, value in fields.items():
        require(np.array_equal(value, prior[key]), 'D replay mismatch '+key)
    require(json.loads(_checked(control/'summary.json', receipt['summary']))
            == json.loads(json.dumps(d.summary(prior))), 'D summary replay')


def labels(panel, geo, a, decisions, root):
    selected = {key: decisions[key][:, 0] for key in ('count', 'verdict')}
    y = d.labels(panel, geo, d.Archive(root, 'audit'), a, selected)
    target = json.loads(geo.read('labels.json'))
    old = [[tile['count'] for tile in row['tiles']] for row in target]
    require(np.array_equal(old, decisions['count'][:, 1:, 0]), 'anchor evidence on both sides')
    events = {'static', 'remove0', 'remove1', 'color0', 'color1', 'move0', 'move1'}
    require(all(set(y['event'][i:i+7]) == events for i in range(0, d.N, 7)), 'event coverage')
    return y


def strata(event):
    masks = {'static': np.broadcast_to((event == 'static')[:, None], (len(event), 2))}
    for key in ('remove', 'move', 'color'):
        side = event[:, None] == np.array([key+'0', key+'1'])
        masks[key] = side
        masks[key+'_opposite'] = side[:, ::-1]
    require((np.stack(list(masks.values())).sum(0) == 1).all(), 'event partition')
    return {k: v[:, :, None] for k, v in masks.items()}


def example(raw, mask, b, j):
    index = np.argwhere(mask)
    if not len(index):
        return None
    i, s, l = map(int, index[0])
    query = 0 if b == 0 else 1+s
    measured = b == 1 or raw['side'][i] == s
    return dict(i=i, side=s, length=d.LENGTHS[l], event=str(raw['event'][i]),
                anchor=int(raw['ids'][i, s, 4]),
                pick=int(raw['picks'][i, query, j]) if measured else None,
                points=int(raw['count'][i, query, j, l]) if measured else None)


def summary(raw):
    truth, base, group = raw['truth'], raw['base'], raw['group']
    danger, passed = truth == 'PENETRATION', base == 'PASS'
    masks = strata(raw['event'])
    moved = masks['move'] & danger
    old = raw['witness'][:, 1, 0]
    require(moved.sum() == 96 and (moved & ~old).sum() == 20, 'C5 moved-side opportunity')
    report = dict(histories=d.N, layouts=24, families=6, lengths=d.LENGTHS, methods=METHODS,
                  pixels_per_query=1024, V3=d.counts(truth, base, base),
                  events={k: dict(actions=3*int(v.sum()), penetration=int((v & danger).sum()),
                                  unsafe_pass=int((v & danger & passed).sum()))
                          for k, v in masks.items()})
    for b, budget in enumerate(BUDGETS):
        picks = raw['picks'][:, 1:] if b else raw['picks'][:, :1]
        hit, final = raw['witness'][:, b], raw['verdict'][:, b]
        scope = np.ones_like(danger) if b else np.broadcast_to(
            (raw['side'][:, None, None] == np.arange(2)[None, :, None]), danger.shape)
        require(not (hit & ~scope[:, None]).any() and np.array_equal(hit[:, 0], old & scope),
                'budget boundary')
        results, compared, pooled, cases = {}, {}, {}, {}
        for j, name in enumerate(METHODS):
            found, verdict = hit[:, j], final[:, j]
            won = found & ~hit[:, 0] & danger
            lost = ~found & hit[:, 0] & danger
            fixed = danger & passed & found
            row = d.counts(truth, base, verdict)
            row.update(queries=int(picks[:, :, j].size), moved=int((picks[:, :, j] != picks[:, :, 0]).sum()),
                       penetration_hits=int((danger & found).sum()), gained=int(won.sum()), lost=int(lost.sum()),
                       move_in=int((moved & old & found).sum()), move_out=int((moved & ~old & found).sum()),
                       move_lost=int((moved & lost).sum()), move_fixed=int((moved & fixed).sum()))
            results[name] = row
            if name in ('H', 'Z', 'anchor', 'geometry', *RGB):
                cases[name] = dict(fixed=example(raw, fixed, b, j),
                                   residual=example(raw, danger & (verdict == 'PASS'), b, j),
                                   harm=example(raw, ~danger & passed & found, b, j),
                                   gain=example(raw, won & moved, b, j),
                                   loss=example(raw, lost & moved, b, j))
        for key in SOURCES:
            j = METHODS.index(key)
            compared[key], pooled[key] = {}, {}
            for k, tag in enumerate(METHODS):
                if k == j or (tag.startswith(('H_', 'Z_')) and not tag.startswith(key+'_')):
                    continue
                win, loss = danger & hit[:, j] & ~hit[:, k], danger & ~hit[:, j] & hit[:, k]
                compared[key][tag] = dict(queries_changed=int((picks[:, :, j] != picks[:, :, k]).sum()),
                                          fixed=int((win & passed).sum()), lost=int((loss & passed).sum()),
                                          hit_gain=int(win.sum()), hit_loss=int(loss.sum()),
                                          move_gain=int((win & moved).sum()), move_loss=int((loss & moved).sum()))
            for mode in SWAPS:
                ids = [METHODS.index(f'{key}_{mode}_{k}') for k in OFFSETS]
                before, after = hit[:, j:j+1], hit[:, ids]
                plus = (before & ~after).mean(1)*danger
                minus = (~before & after).mean(1)*danger
                pooled[key][mode] = breakdown(plus, minus, masks, passed, group)
        by_event = {name: breakdown((hit[:, j] & ~old & danger).astype(int),
                                    (~hit[:, j] & old & scope & danger).astype(int), masks, passed, group)
                    for j, name in enumerate(METHODS) if name in (*SOURCES, *RGB, 'geometry')}
        report[budget] = dict(results=results, compared=compared, correct_minus_donor=pooled,
                              vs_anchor=by_event, examples=cases, move_in=int((moved & old & scope).sum()),
                              move_out=int((moved & ~old & scope).sum()),
                              move_unqueried=int((moved & ~scope).sum()))
    return report


def breakdown(plus, minus, masks, passed, group):
    """Recipient-weighted gains/losses. Layout and family vectors retain both directions."""
    def totals(mask):
        return [float((a*mask).sum()) for a in (plus, minus, plus*passed, minus*passed)]

    def grouped(keys):
        return [np.bincount(keys, weights=a.sum((1, 2))).tolist() for a in (plus, minus)]

    return dict(total=totals(True), events={k: totals(v) for k, v in masks.items()},
                layout=grouped(group), family=grouped(group//4))


def main(out, root, control, pin):
    import torch
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and pin == CONTROL, 'CPU and control pin')
    torch.set_num_threads(1)
    panel, geo, hy = (d.Archive(root, key) for key in ('panel', 'geo', 'hy'))
    address = blind(panel, geo, hy)
    first = d.seal(out/'addresses.npz', address)
    a = _npz(out/'addresses.npz', first, address)
    decisions = reread(panel, a)
    second = d.seal(out/'decisions.npz', decisions)
    data = _npz(out/'decisions.npz', second, decisions)
    raw = dict(**a, **data, **labels(panel, geo, a, data, root), methods=np.array(METHODS))
    verify(control, pin, raw)
    private = d.seal(out/'private.npz', raw)
    report = summary(raw)
    dump(out/'done.json', dict(script=digest(__file__), controlled=digest(d.__file__),
                               parents=d.RUNS, control=pin, addresses=first, decisions=second,
                               private=private, summary=dump(out/'summary.json', report)))
    for budget in BUDGETS:
        print(budget, {name: report[budget]['results'][name]['fixed'] for name in METHODS}, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
