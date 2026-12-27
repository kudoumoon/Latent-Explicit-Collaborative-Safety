"""C14-E. Historical proxy motion ablation on development histories, offline only."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import catalog, verified_bank
from experiments.E4_67C13_applicability import historic as h, oracle as o, scoring as s
from . import targets, transport

MODES = ('hold', 'query', 'linear', 'scheduled')
LABELS = ('BLOCK', 'FREE', 'CONTACT', 'navigation', 'STOP')
STATES = ('neither', 'entered', 'lost', 'both')


def margin(xy, height, distance, axes):
    """Minimum adjusted distance to the swept axis over all 121 nodes, in metres."""
    require(axes.shape[1:] == (121, 2) and (distance >= 0.).all()
            and (distance <= .01).all(), 'grid and proximity')
    out = np.empty((len(xy), len(axes)))
    dz = np.maximum(abs(height-1.)-.3, 0.)
    for start in range(0, len(xy), 128):
        idx = slice(start, start+128)
        x, y = xy[idx].T
        d2 = (axes[..., 0, None]-x)**2+(axes[..., 1, None]-y)**2
        out[idx] = (np.sqrt(d2.min(1)+dz[idx]**2)+distance[idx]+o.TOL).T
    require(np.isfinite(out).all(), 'nonfinite distance')
    return out


def evaluate(xyz, time, distance, actions, cfg, radius):
    """Each node is compared in the frame of the corresponding hypothetical body."""
    path = actions[:, None]*o.T[:, None]
    base, hd = h.past(cfg, time)
    local = o.rotate(xyz[:, :2]-base, -hd)
    scores = [margin(xyz[:, :2], xyz[:, 2], distance, path)]
    for mode in ('frozen', 'linear', 'scheduled'):
        centre, angle, _ = o.pose(cfg, mode, radius)
        axes = o.rotate(path-centre, -angle)
        scores.append(margin(local, xyz[:, 2], distance, axes))
    return np.stack(scores, -1)


def replay(scheduled, packed, history, address):
    """Require equality at every address, including unsupported ones."""
    mask = np.zeros((*packed.shape[:2], 8*packed.shape[-1]), bool)
    mask[history, :, address] = scheduled
    require(np.array_equal(np.packbits(mask, axis=-1), packed), 'C14-A scheduled bit replay')


def reconstruct(root, prep, target):
    stamp = h.check(target, transport.A)
    require(stamp['prep'] == h.PINS['prep1'] and stamp['archive'] == targets.G2, 'A parents')
    meta = h.check(prep, h.PINS['prep1'])
    mapping = json.loads(h._checked(prep/'private.json', meta['mapping']))
    geo = json.loads(h._checked(prep/'geo/index.json', meta['geo']))
    src = json.loads(h._checked(target/'dev_sources.json', stamp['dev']['inputs']))
    a = h._npz(target/'dev.npz', stamp['dev']['data'], targets.FIELDS)
    close = a['distance'] <= .01
    role = np.where(close.sum(1) == 1, close.argmax(1), -1)
    require(np.array_equal(role, a['role']) and role.shape == (90, h.mv.COUNT)
            and not ((role >= 0) & ~a['valid']).any(), 'unique A addresses')
    hist, addr = np.nonzero(role >= 0)
    actor = role[hist, addr]
    distance = a['distance'][hist, actor, addr]
    score = np.full((len(addr), 34, len(MODES)), np.nan)
    age = np.empty(len(addr))
    xyz = np.empty((len(addr), 3))
    rows = {r['trial']: r for r in catalog(root, 'dev')}
    for i in range(90):
        key = f'{231+i:03d}'
        entry = mapping[key]
        row = rows.pop(entry['trial'])
        uid = row['group']
        plan = root/'dynamic/counterfactual/plans'/uid/'design.json'
        rec = src.pop(key)
        d = json.loads(h._checked(plan, rec['plan']))
        require(d['id'] == uid and d['split'] == entry['split'] == 'dev'
                and d['scene'] == row['scene'] and d['mechanism'] == row['family'], 'design')
        x = h._npz(prep/'geo'/(key+'.npz'), geo[key], (*h.CAL, 'actions_m', 'depth_m'))
        verified_bank(uid, x['actions_m'][np.argsort(entry['order'])])
        points, valid, time = h.sample(x)
        require(np.array_equal(valid, a['valid'][i]), 'depth support')
        primary = dict(mech=d['base_law'], param=d['arms_param'][row['arm']],
                       **{k: d[k] for k in ('theta0', 'v0', 'p0')})
        for j, cfg in enumerate((primary, d['actor2_cfg'])):
            k = np.flatnonzero((hist == i) & (actor == j))
            if not len(k):
                continue
            model = rec['models'][j]
            require(model['kind'] == 'rigid' and a['kinds'][i, j] == 1, 'rigid role')
            ids = addr[k]
            raw = points[ids]
            xyz[k] = np.c_[raw[:, 0], raw[:, 2], 1.-raw[:, 1]]
            age[k] = -time[ids]
            motion = targets.displacements(xyz[k, :2], -age[k], cfg, model['radius'])
            require(np.allclose(motion, a['targets'][i, ids], atol=1e-12, rtol=0),
                    'scheduled transport')
            score[k] = evaluate(xyz[k], -age[k], distance[k], x['actions_m'][:, [0, 2]],
                                cfg, model['radius'])
        if (i+1) % 10 == 0:
            print('dev', i+1, flush=True)
    require(not rows and not src and np.isfinite(score).all(), 'complete dev roster')
    slot = addr//h.mv.CELLS
    require(np.allclose(age, (12-slot)/6., atol=2e-6, rtol=0), 'observed clock')
    hit = score < .199
    replay(hit[..., -1], a['proof'], hist, addr)
    return dict(history=hist, address=addr, role=actor, age=age, slot=slot, xyz=xyz,
                distance=distance, score=score, hit=hit)


def cohort(table, clock):
    data, masks, rows, _ = s.cohort(table, clock)
    ix = data['ix']
    names = np.empty((90, 34), dtype='U10')
    for key, label in zip(('dynamic', 'free', 'contact', 'navigation', 'stop'), LABELS):
        names.flat[ix[masks[key]]] = label
    group = np.empty(90, int)
    group[ix[:, :, 0]//34] = np.arange(30)[:, None]
    edges = h._npz(clock/'intervals.npz', h.check(clock, s.CLOCK)['edges'],
                   ('edges', 'contacts'))['edges']
    absent = np.ones_like(names, bool)
    absent[edges[:, 0].astype(int), edges[:, 1].astype(int)] = False
    pairs = rows['across']
    require(pairs.shape == (180, 2) and len(np.unique(pairs[:, 0])) == 111
            and (names.ravel()[pairs] == ['BLOCK', 'FREE']).all()
            and (pairs[:, 0] % 34 == pairs[:, 1] % 34).all()
            and (group[pairs[:, 0]//34] == group[pairs[:, 1]//34]).all()
            and (absent & (names == 'BLOCK')).sum() == 86, 'paired and V3 strata')
    return dict(label=names, group=group, scene=data['scene'][group], pairs=pairs,
                absent=absent, ix=ix, y=data['y'], gate=data['gate'])


def transitions(counts):
    """Each row counts one candidate's same-source addresses in each of 16 states."""
    bits = (np.arange(16)[:, None] & (1 << np.arange(4))) != 0
    totals = counts.sum(0)
    any_hit = (counts @ bits) > 0
    info = dict(candidates=len(counts), unsupported=int((counts.sum(1) == 0).sum()),
                addresses=int(totals.sum()), any_hits=any_hit.sum(0).tolist(),
                address_hits=(totals @ bits).tolist(), changes={})
    for i, j in combinations(range(4), 2):
        before, after = any_hit[:, i], any_hit[:, j]
        states = 2*bits[:, i]+bits[:, j]
        same = [int(totals[states == k].sum()) for k in range(4)]
        any_address = np.bincount(2*before+after, minlength=4).tolist()
        common = int((counts[:, states == 3].sum(1) > 0).sum())
        info['changes'][MODES[i]+'_to_'+MODES[j]] = dict(
            same_address=same, any_address=any_address, shared_candidates=common,
            disjoint_both=any_address[3]-common)
    return info


def aggregate(hist, hit, n):
    """16-bin histogram over proxy × candidate rows. Bits follow MODES."""
    counts = np.zeros((n, hit.shape[1], 16), np.int32)
    pattern = hit.astype(np.int8) @ (1 << np.arange(4))
    np.add.at(counts, (hist[:, None], np.arange(hit.shape[1]), pattern), 1)
    require(counts.sum() == hit.shape[0]*hit.shape[1], 'proxy accounting')
    return counts


def paired(hit, pairs):
    """Count neither, FREE only, BLOCK only, both per mode, allowing shared BLOCK rows."""
    block, free = hit.reshape(-1, 4)[pairs].transpose(1, 0, 2)
    state = 2*block+free
    tables = {}
    for i, j in combinations(range(4), 2):
        table = np.bincount(4*state[:, i]+state[:, j], minlength=16).reshape(4, 4)
        tables[MODES[i]+'_to_'+MODES[j]] = table.tolist()
    return dict(n=len(pairs), states=[np.bincount(x, minlength=4).tolist() for x in state.T],
                changes=tables)


def summarize(proxy, cohort):
    hist, hit = proxy['history'], proxy['hit']
    labels, absent, pairs = (cohort[k] for k in ('label', 'absent', 'pairs'))
    block = labels == 'BLOCK'
    matched = np.zeros_like(block)
    matched.flat[pairs[:, 0]] = True
    use = {name: labels == name for name in LABELS}
    use.update(all=np.ones_like(block), absent=block & absent, matched=matched,
               matched_absent=matched & absent)
    require(use['matched_absent'].sum() == 50, 'matched absent')
    sections = {}
    for name, choose in [('all', proxy['role'] >= 0), ('primary', proxy['role'] == 0),
                         ('secondary', proxy['role'] == 1)]:
        counts = aggregate(hist[choose], hit[choose], len(labels))
        any_hit = counts @ ((np.arange(16)[:, None] & (1 << np.arange(4))) != 0) > 0
        subset = absent.ravel()[pairs[:, 0]]
        part = dict(proxies=int(choose.sum()), by_label={k: transitions(counts[m])
                                                       for k, m in use.items()},
                    paired=paired(any_hit, pairs), paired_absent=paired(any_hit, pairs[subset]))
        if name == 'all':
            require(any_hit[..., -1].sum() == 130 and any_hit[..., -1][block].sum() == 130
                    and any_hit[..., -1][matched].sum() == 83, 'A and G2 support')
            part['block_by_scene'] = {str(i): transitions(counts[block & (cohort['scene'] == i)[:, None]])
                                      for i in np.unique(cohort['scene'])}
            part['block_by_slot'] = {}
            for slot in range(12):
                pick = proxy['slot'] == slot
                group = aggregate(hist[pick], hit[pick], len(labels))
                part['block_by_slot'][str(slot)] = transitions(group[block])
        sections[name] = part
    return dict(modes=MODES, transition_order=STATES, pair_order=['neither', 'FREE', 'BLOCK', 'both'],
                slot_age_seconds=((12-np.arange(12))/6.).tolist(), roles=sections)


def main(out, root, prep, target, clock, table):
    proxy = reconstruct(root, prep, target)
    data = cohort(table, clock)
    summary = summarize(proxy, data)
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **proxy, **data)
    h.dump(out/'done.json', dict(prep=h.PINS['prep1'], target=transport.A, clock=s.CLOCK,
                                 table=s.EVAL, private=h.digest(out/'private.npz'),
                                 summary=h.dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
