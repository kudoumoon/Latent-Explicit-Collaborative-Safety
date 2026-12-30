"""I5. Post-hoc audit of the 23 withdrawn G4 warnings on F3 train.

Remove assigned logit contributions, leaving the original pooling winners fixed.
Three instance IDs classify a ray, without establishing material correspondence.
Scoring-only data and ablations never enter predictions or action selection.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68F_relations.targets import Pack, indexed, dispatch_keys
from experiments.E4_68G_relations.compare import PUBLIC
from experiments.E4_68G_relations.feedback import digest, seal
from experiments.E4_68G_relations.posterior import private_csv
from experiments.E4_68H5_update.recount import ACTIONS
from .bind import JUDGE, close, save, transfer


BIND = '997a8fa0df8d1a56510381a3264d9eaa322245ca439af90aab8850dafa6666fe'
CLASSES = ('always_active', 'switch_active', 'never_active')
REMOVALS = (*CLASSES, 'ever_active', 'any_id_switch', 'end_active', 'end_other')


def partition(ids, active, valid):
    """Partition complete observations. Other-to-other switches count separately."""
    f.check(ids.shape == valid.shape and ids.ndim == 2 and len(ids) == 3
            and valid.dtype == bool, 'three instance frames')
    complete = valid.all(0)
    member = ids == active
    ever = member.any(0)
    always = member.all(0)
    groups = dict(always_active=always, switch_active=ever & ~always,
                  never_active=~ever, ever_active=ever,
                  any_id_switch=(ids != ids[-1]).any(0),
                  end_active=member[-1], end_other=~member[-1])
    return {key: mask & complete for key, mask in groups.items()}


def contributions(b, c, groups, last_active, swept, g4, free):
    """Count rays once across halves. Retain both signed sums for cancellation."""
    f.check(b.shape == c.shape == (2, len(last_active)) and np.isfinite(c).all()
            and np.isfinite(b.max()) and g4 >= .5 > free, 'withdrawal')
    eligible = sum(groups[k].astype(int) for k in CLASSES)
    f.check((eligible <= 1).all() and not c[:, eligible == 0].any(), 'invalid contributor')
    delta = float(c.sum())
    close(transfer(np.asarray(g4), delta), free, 'probability conservation')
    close(delta, np.log(free)-np.log1p(-free)-np.log(g4)+np.log1p(-g4), 'logit conservation')
    top = (b == b.max()).any(0)
    projected = (b > 0).any(0)
    changed = (c != 0).any(0)
    other = swept & ~last_active
    record = dict(g4=g4, free=free, delta=delta, contributors=int(changed.sum()),
                  projected_active=int((projected & last_active).sum()),
                  projected_other=int((projected & ~last_active).sum()),
                  swept_active=int((swept & last_active).sum()), swept_other=int(other.sum()),
                  swept_other_unchanged=int((other & ~changed).sum()),
                  top_active=int((top & last_active).sum()), top_other=int((top & ~last_active).sum()),
                  top_other_unchanged=int((top & ~last_active & ~changed).sum()))
    for key in REMOVALS:
        mask = groups[key]
        selected = c[:, mask]
        record['rays_'+key] = int((changed & mask).sum())
        record['negative_'+key] = float(np.minimum(selected, 0.).sum())
        record['positive_'+key] = float(np.maximum(selected, 0.).sum())
        record['delta_'+key] = float(selected.sum())
        record['without_'+key] = float(transfer(np.asarray(g4), c[:, ~mask].sum()))
    close(sum(record['delta_'+k] for k in CLASSES), delta, 'ray partition')
    record['other_and_active_restores'] = bool(other.any() and record['without_ever_active'] >= .5)
    record['unchanged_other_and_active_restores'] = bool(
        (other & ~changed).any() and record['without_ever_active'] >= .5)
    return record


def gap_state(bounds):
    lo, hi = bounds
    f.check(np.isfinite(lo) and (hi is None or (np.isfinite(hi) and lo <= hi)), 'gap bounds')
    if hi is not None and hi < -.001:
        return 'BLOCK'
    if lo > .001:
        return 'FREE'
    if hi is not None and lo >= -.001 and hi <= .001:
        return 'CONTACT'
    return 'REVIEW'


def physical(truth, event, label):
    e = event['events']['penetration']
    f.check(truth['candidate_key'] == event['candidate_key']
            and label == truth['labels']['lecs'] == gap_state(truth['gap_m'])
            and (e['interval'] is not None) == (label == 'BLOCK'), 'physical outcome')
    data = dict(label=label, touch=event['first_touch_owner'], penetration=e['owner'])
    for name in ('fixed', 'active'):
        bounds = truth[name+'_gap_m']
        data[name] = gap_state(bounds)
        data[name+'_lo'], data[name+'_hi'] = bounds
    return data


def summarize(cases):
    flags = ('projected_active', 'projected_other', 'swept_active', 'swept_other',
             'swept_other_unchanged', 'top_active', 'top_other', 'top_other_unchanged',
             'other_and_active_restores', 'unchanged_other_and_active_restores')
    return dict(n=len(cases), histories=len({r['h'] for r in cases}),
                parents=len({r['h']//3 for r in cases}),
                physical=dict(Counter(r['fixed']+'/'+r['active'] for r in cases)),
                touch=dict(Counter(r['touch'] for r in cases)),
                penetration=dict(Counter(r['penetration'] for r in cases)),
                present={k: sum(bool(r[k]) for r in cases) for k in flags},
                removal={k: dict(contributed=sum(r['rays_'+k] > 0 for r in cases),
                                 restored=sum(r['without_'+k] >= .5 for r in cases),
                                 signed=sum(r['delta_'+k] for r in cases),
                                 negative=sum(r['negative_'+k] for r in cases),
                                 positive=sum(r['positive_'+k] for r in cases))
                         for k in REMOVALS})


def observations(pack, folder, hist, model, k, z):
    from .trace import G, extract

    key = hist['history_key']
    poses = extract(pack, folder+'object_poses/'+key+'.npz', ('active_id', 'sensor_world'))
    active = int(poses['active_id'].item())
    mask = extract(pack, folder+'instance_masks/'+key+'.npz', ('instance',))['instance']
    f.check(mask.shape == (49, 360, 624) and active == model['instance']
            and np.array_equal(model['G_habitat_to_physics'], G)
            and model['body']['axis_z_m'] == [.7, 1.3] and model['body']['radius_m'] == .2,
            'mask and geometry')
    ids = mask[f.FRAMES, 6::12, 6::12].reshape(3, -1)
    y, x = np.divmod(np.arange(f.PATCHES), 52)
    rays = f.rays(x*12+6, y*12+6, k, np.eye(3))
    camera = poses['sensor_world'][48]
    xyz = (z[-1, :, None]*rays @ camera[:3, :3].T + camera[:3, 3]) @ G.T
    xyz[:, :2] -= model['start_xy_m']
    return ids, active, xyz


def main(out, root, public, judge, bind):
    from .trace import capsule_sq, roster

    f.check(digest(bind/'done.json') == BIND and digest(judge/'done.json') == JUDGE, 'receipts')
    meta = json.loads((bind/'done.json').read_bytes())
    f.check(meta['public'] == PUBLIC == digest(public) and meta['judge'] == JUDGE
            and meta['sources'] == digest(bind/'sources.npz'), 'frozen sources')
    _, col = roster(judge)
    g4, free, y = map(col, ('g4', 'free', 'y'))
    focus = (g4 >= .5) & (free < .5)
    f.check(focus.sum() == 23 and y[focus].sum() == 7 and not col('contact')[focus].any(),
            'H5 withdrawals')
    with np.load(public, allow_pickle=False) as data:
        z = data['z'][:, f.FRAMES].reshape(39, 3, -1)
        k, action = data['k'], data['action']
        f.check(np.array_equal(z > 0, data['valid'][:, f.FRAMES].reshape(z.shape)), 'depth')
    with np.load(bind/'sources.npz', allow_pickle=False) as cache:
        b, c = cache['static'], cache['change']
        f.check(b.shape == c.shape == (39, 34, 2, f.PATCHES), 'source shapes')
    pack, routes = Pack(root), f.requests(root)
    cases, masks, active_ids = [], [], []
    for h in np.flatnonzero(focus.any(1)).tolist():
        sample = f'Sample_{h//3+1:06d}/'
        hist = pack.read(sample+'metadata/lineage.json')['histories'][h % 3]
        req = indexed(pack.read(sample+'actions/request.json')['requests'], 'history_key')
        keys = dispatch_keys(req[hist['history_key']])
        path, intrinsic, ends = routes[h]
        f.check(path == (root/sample/hist['observation_path']).resolve()
                and np.array_equal(k[h], intrinsic) and np.allclose(action[h], ends, atol=1e-9,
                rtol=0.), 'route')
        folder = sample+'scoring/'
        model = pack.read(folder+'geometry/model.json')
        truth = indexed(pack.read(folder+'physical_truth.json')['rows'], 'candidate_key')
        events = indexed(pack.read(folder+'collision.json')['rows'], 'candidate_key')
        ids, active, xyz = observations(pack, folder, hist, model, k[h], z[h])
        groups = partition(ids, active, z[h] > 0)
        for a in np.flatnonzero(focus[h]).tolist():
            key = keys[a]
            ref = truth[key]
            info = physical(ref, events[key], 'BLOCK' if y[h, a] else 'FREE')
            swept = (z[h, -1] > 0) & (capsule_sq(xyz, np.asarray(ref['delta_world_xy_m'])) < .199**2)
            attrib = contributions(b[h, a], c[h, a], groups, ids[-1] == active, swept,
                                   g4[h, a], free[h, a])
            cases.append(dict(h=h, a=a, **info, **attrib))
            masks.append(ids)
            active_ids.append(active)
    f.check(len(cases) == 23, 'case roster')
    private_csv(out/'actions.csv', cases)
    saved = save(out, 'instances.npz', ids=np.stack(masks), active=np.array(active_ids),
                 ha=np.array([[r['h'], r['a']] for r in cases]))

    def split(group):
        return {label: summarize([r for r in group if r['label'] == label])
                for label in ('BLOCK', 'FREE')}

    seal(out, bind=BIND, judge=JUDGE, actions=ACTIONS, public=PUBLIC, sources=meta['sources'],
         files={'actions.csv': digest(out/'actions.csv'), 'instances.npz': saved},
         totals=split(cases), groups={str(i): split([r for r in cases if r['h']//3 == i])
                                     for i in sorted({r['h']//3 for r in cases})},
         scope='F3 train only. Frozen logit allocation, scoring-only instance categories. '
               'Other means a non-target instance. Swept is frozen frame 48 support only.',
         threshold=.5, execution=None)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
