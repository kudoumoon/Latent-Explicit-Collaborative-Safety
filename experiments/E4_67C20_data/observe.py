"""C20 paired observability audit. No model, no future fields, no held-out trial."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump, fingerprint
from experiments.E4_67C11_value.v3_adapter import GRIDS
from wms import smb_diverse, smb_frozen
from wms.safemove import require
from wms.smb import Development


def grid(a):
    u, du, v, dv = GRIDS[a.shape[-2:]]
    return a[..., v:v+60*dv:dv, u:u+80*du:du]


def depth_delta(a, b):
    """Physical units. Invalid to valid changes are a separate variable."""
    require(a.shape == b.shape and a.ndim == 3, 'paired depth')
    valid = (a > 0) & (b > 0)
    delta = valid & (np.abs(a.astype(float)-b) > .02)
    return dict(depth=delta.sum((1, 2)).tolist(), grid=grid(delta).sum((1, 2)).tolist(),
                validity=((a > 0) != (b > 0)).sum((1, 2)).tolist())


def compare(a, b):
    require(all(np.allclose(a[k], b[k], atol=1e-6, rtol=0)
                for k in ('K_rgb', 't_s', 'camera_cv', 'request_cv')), 'pair geometry')
    diff = depth_delta(a['depth_m'], b['depth_m'])
    diff['rgb'] = np.any(a['rgb'] != b['rgb'], axis=-1).sum((1, 2)).tolist()
    diff['last_equal'] = all(np.array_equal(a[k][-1], b[k][-1])
                             for k in ('rgb', 'depth_m', 'valid'))
    return diff


def alignment(short, long):
    """Express the 25-frame observation and proposal in the late camera."""
    t = long['camera_cv'][24]
    early = t @ short['request_cv'][0]
    late = long['request_cv'][0]
    require(early.shape == late.shape == (13, 4, 4), 'F1 plan shape')
    fraction = np.linspace(0., 1., 10)
    def resample(points):
        return np.array([np.interp(fraction, np.linspace(0., 1., 13), a)
                         for a in points[:, :3, 3].T]).T
    camera_err = np.max(np.abs(t @ short['camera_cv']-long['camera_cv'][:25]))
    suffix_err = np.linalg.norm(early[3:, :3, 3]-resample(late), axis=-1).max()
    # Actual lateral camera motion is eased. Compare its spatial segment, not speed.
    path = long['camera_cv'][24:, :3, 3]
    u = np.arange(25)/24.
    prefix = early[0, :3, 3]+(.5-.5*np.cos(np.pi*u[:, None]))*(
        early[3, :3, 3]-early[0, :3, 3])
    return dict(camera=float(camera_err), suffix_m=float(suffix_err),
                prefix_m=float(np.linalg.norm(prefix-path, axis=-1).max()),
                aligned=bool(max(camera_err, suffix_err, np.linalg.norm(prefix-path, axis=-1).max())
                             <= .0001),
                same=all(np.array_equal(short[k], long[k][:25])
                         for k in ('rgb', 'depth_m', 'valid', 't_s'))
                and np.array_equal(short['K_rgb'], long['K_rgb']))


def f1(rows, obs, queues):
    def pick(q):
        return [i for i, r in enumerate(rows) if queues[r['trial']] == q]
    i, j = pick('uncertainty_only')
    k, l = pick('reveal')
    n, = pick('never_seen_control')
    a, b = obs[i], obs[j]
    return dict(early=[i, j], late=[k, l], never=n, identical=fingerprint(a) == fingerprint(b),
                never_distinct=fingerprint(a) != fingerprint(obs[n]),
                align=[alignment(a, obs[k]), alignment(b, obs[l])],
                signal=compare(obs[k], obs[l]))


def manifest(root, split):
    """Observe only the pinned catalogue and byte counts, never parse truth packages."""
    base = root/'dynamic'
    routes = smb_diverse._routes(root, split)
    name = 'collection/raw_hashes.csv'
    parts = smb_diverse._verified(base/name, smb_diverse.PINS[name])
    catalog = {r['relative']: r for r in smb_diverse._rows(parts)}
    def check(item):
        if item not in catalog:
            return 'no_record'
        p = base/item
        if not p.is_file():
            return 'absent'
        require(p.stat().st_size == int(catalog[item]['bytes']), 'asset size mismatch')
        return 'listed_size_ok'
    result = {}
    for trial, (r, pins) in routes.items():
        if r['family'] == 'F4':
            continue
        p = Path(pins[0][0])
        result[trial] = {key: check(str(path)) for key, path in (
            ('attribution', p.with_suffix('.truth.npz')), ('registration', p.parent/'done.json'),
            ('geometry', p.parent/'geometry.npz'), ('design', p.parent/'design.json'))}
    return result


def diverse(rows, obs, inventory):
    pairs = [dict(i=i, j=j, signal=compare(obs[i], obs[j]))
             for i, j in combinations(range(len(obs)), 2)]
    lags = []
    if rows[0]['family'] == 'F3':
        for i, x in enumerate(obs):
            for lag in (6, 12):
                same = np.allclose(x['camera_cv'][-1-lag], x['camera_cv'][-1], atol=2e-5, rtol=0)
                r = dict(i=i, lag=lag, same_pose=bool(same))
                if same:
                    d = x['depth_m']
                    r.update({k: v[0] for k, v in depth_delta(d[[-1-lag]], d[[-1]]).items()})
                lags.append(r)
    return dict(pairs=pairs, lags=lags, assets=[inventory[r['trial']] for r in rows])


def collect(root, protocol, split):
    dev = Development(root, split=split)
    rows = [r for r in dev.roster(protocol) if r['family'] != 'F4']
    groups = defaultdict(list)
    for r in rows:
        groups[r['group']].append(r)
    control = protocol == 'f1_control'
    counts = {(True, 'train'): (24, 120), (True, 'dev'): (6, 30),
              (False, 'train'): (61, 195), (False, 'dev'): (21, 68)}
    require((len(groups), len(rows)) == counts[control, split], 'scope')
    if control:
        lookup = {r['trial']: r['queue'] for r in smb_frozen.catalog(root, split)}
    else:
        lookup = manifest(root, split)
    records = []
    for group in groups.values():
        obs = [dev.read(protocol, r['trial'], depth=True) for r in group]
        out = f1(group, obs, lookup) if control else diverse(group, obs, lookup)
        records.append(dict(rows=group, features=out, inputs=[fingerprint(x) for x in obs]))
        del obs
        if len(records) % 5 == 0:
            print(split, len(records), '/', len(groups), flush=True)
    return records


def tally(groups, refs, control):
    z = Counter(groups=len(groups), requests=sum(len(g['rows']) for g in groups),
                scenes=len({g['rows'][0]['scene'] for g in groups}))
    labels = Counter()
    first = defaultdict(list)
    for g in groups:
        y = [[r['status'] for r in refs[v['trial']]] for v in g['rows']]
        labels.update(v for row in y for v in row)
        o = g['features']
        if control:
            for when in ('early', 'late'):
                i, j = o[when]
                z[when+'_flip'] += int({y[i][0], y[j][0]} == {'BLOCK', 'FREE'})
            for name in ('identical', 'never_distinct'):
                z[name] += int(o[name])
            for name in ('aligned', 'same'):
                z[name] += int(all(x[name] for x in o['align']))
            s = o['signal']
            for channel in ('rgb', 'depth', 'grid', 'validity'):
                change = [j for j, count in enumerate(s[channel]) if count]
                if change:
                    first[channel].append(change[0])
            z['prefix_differences'] += int(any(any(s[k][:25]) for k in ('rgb', 'depth', 'validity')))
            z['late_both_valid_delta'] += int(s['depth'][-1] > 0)
            z['late_grid_delta'] += int(s['grid'][-1] > 0)
            z['frame_with_dense_only'] += int(any(
                a > 0 and b == 0 for a, b in zip(s['depth'], s['grid'], strict=True)))
            continue
        for entry in o['assets']:
            for k, v in entry.items():
                z[k+'_'+v] += 1
        for r in o['lags']:
            k = 'lag'+str(r['lag'])+'_'
            z[k+'total'] += 1
            if r['same_pose']:
                z[k+'aligned'] += 1
                z[k+'dense_delta'] += int(r['depth'] > 0)
                z[k+'grid_delta'] += int(r['grid'] > 0)
                z[k+'validity_delta'] += int(r['validity'] > 0)
        support = set()
        for pair in o['pairs']:
            s = pair['signal']
            z['pairs'] += 1
            z['same_last'] += int(s['last_equal'])
            f = {k: any(s[k]) for k in ('depth', 'grid', 'rgb')}
            for k, v in f.items():
                z[k+'_distinct'] += int(v)
            for j, (u, v) in enumerate(zip(y[pair['i']], y[pair['j']], strict=True)):
                typ = 'original' if j == 0 else 'stop' if j == 1 else 'other'
                z[typ+'_pairs'] += 1
                if {u, v} != {'FREE', 'BLOCK'}:
                    continue
                support.add(typ)
                z[typ+'_flip'] += 1
                z[typ+'_flip_same_last'] += int(s['last_equal'])
                z[typ+'_flip_dense_no_grid'] += int(f['depth'] and not f['grid'])
                z[typ+'_flip_rgb_no_dense'] += int(f['rgb'] and not f['depth'])
        for typ in support:
            z[typ+'_groups_with_flip'] += 1
    return dict(counts=dict(z), labels=dict(labels),
                first_frame={k: dict(Counter(v)) for k, v in first.items()})


def run(out, root, protocol):
    require(protocol in ('diverse', 'f1_control'), 'scope')
    raw = {k: collect(root, protocol, k) for k in ('train', 'dev')}
    pin = dump(out/'observations.json', raw)
    require(digest(out/'observations.json') == pin, 'observations')
    from wms.smb_evaluation import references
    summary, private = {}, {}
    for split, groups in raw.items():
        dev = Development(root, split=split)
        allowed = [r for r in dev.roster(protocol) if r['family'] != 'F4']
        class Filter:
            def __init__(self):
                self.root, self.split = root, split

            def roster(self, name):
                require(name == protocol, 'reference scope')
                return allowed
        ref = references(Filter(), protocol)
        private[split] = ref
        summary[split] = {f: tally([g for g in groups if g['rows'][0]['family'] == f],
                                   ref, protocol == 'f1_control')
                          for f in sorted({g['rows'][0]['family'] for g in groups})}
    dump(out/'done.json', dict(observations=pin, labels=dump(out/'labels.json', private),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
