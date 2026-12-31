"""M24 offline r4 attribution. OUT DATA PANEL MODEL. Keep cases.npz private.

All fields below are privileged. A later supervised fit may use component
outcomes from its training folds only. Never use them to choose observations,
actions or predictions for a scored fold. The fixed certificate describes the
first-touch proxy. It does not identify the material at first penetration.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import arm_truth as truth


PANEL = '658e5a8f764fe755801b4f7d6d9fb16154054acb090fe7a378714a71ac0056ec'
MODEL = 'dd01e5d75bc233ec4560b8bb926d195b9e98fc0a4c2985d73cb702e27056c234'
FAMILIES = {2: 48, 3: 39, 5: 39, 6: 36}


def indexed(rows, field):
    groups = {r[field]: r for r in rows}
    check(len(groups) == len(rows), 'duplicate '+field)
    return groups


def inputs(out, data, panel, model):
    dependencies = [line.split(None, 1) for line in (out/'dependencies').read_text().splitlines()]
    for root, pin in ((panel, PANEL), (model, MODEL)):
        file = root/'done.json'
        check([v for v, name in dependencies if Path(name) == file] == [pin]
              and digest(file) == pin, 'scoring receipt')
        meta = json.loads(file.read_bytes())
        check(digest(root/'cases.npz') == meta['files']['cases.npz'], 'scoring cases')
    check(digest(data/'done.json') == truth.DATA, 'M3 receipt')
    meta = json.loads((data/'done.json').read_bytes())
    for k, suffix in [('private', '.json'), ('public', '.npz'), ('targets', '.npz')]:
        check(digest(data/(k+suffix)) == meta[k], 'M3 '+k)
    roster = json.loads((data/'private.json').read_bytes())
    with np.load(panel/'cases.npz') as p, np.load(model/'cases.npz') as z, \
            np.load(data/'targets.npz') as target, np.load(data/'public.npz') as sensor:
        ids = z['ids']
        check(all(np.array_equal(p[k], target[k]) for k in target.files)
              and np.array_equal(ids, np.flatnonzero(p['eligible']))
              and np.array_equal(p['eligible'], p['family'] != 1)
              and Counter(p['family'][ids]) == FAMILIES, 'M18 training roster')
        cases = {k: p[k][ids] for k in ('y', 'contact', 'linked', 'family', 'component', 'fold')}
        hy, geo = z['hy'], z['geometry']
        check(hy.shape == geo.shape == cases['y'].shape == (162, 34)
              and all(np.isin(x, (0, 1)).all() for x in (hy, geo)), 'M23 alert coverage')
        cases.update(ids=ids, quiet=(hy == 0) & (geo == 0))
        actions = sensor['action'][ids]
    check(not (cases['y'] & cases['contact']).any()
          and (cases['quiet'] & cases['y']).sum() == 472, 'M23 joint misses')
    return cases, roster, actions


def dispatch(row, keys, route, request):
    path = Path(row['path'])
    for rec in (route, request):
        check((rec['split'], rec['protocol'], rec['family'], rec['query_frame'])
              == ('train', 'diverse', row['family'], 48)
              and rec['group_key'] == row['event']
              and rec['observation_path'] == path.relative_to(path.parents[1]).as_posix()
              and all(rec[k+'_key'] == row[k] for k in
                      ('history', 'request', 'branch', 'decision', 'parent'))
              and rec['trial_key'] == row['trial_key'], 'history identity')
    bank = request['candidates']
    order = [c['native_idx'] for c in bank]
    check(route['raw_arm'] == row['arm'] and route['trial'] == row['trial']
          and route['raw_group'] == row['raw_group'] and request['duration_s'] == 1.
          and len(set(keys)) == 34 and [c['candidate_key'] for c in bank] == keys
          and [c['dispatch_idx'] for c in bank] == list(range(34))
          and order == route['order_dispatch_to_native'] and sorted(order) == list(range(34)),
          'dispatch mapping')
    return [c['bank_row'] for c in bank]


def certificate(row, candidate, expected, touch, cert):
    """A missing candidate row gives no certificate. A missing file fails verification."""
    if cert is None:
        return dict(visibility='unavailable', core_frames=-1, owner_unique=-1,
                    certificate_type='unavailable')
    check(cert['history_key'] == row['history'] and cert['family'] == row['family']
          and cert['candidate_key'] == candidate and cert['label'] == expected
          and touch == 'static', 'fixed witness identity')
    n = cert['core_frames']
    outside = cert['no_historical_frustum']
    check(isinstance(outside, bool) and 0 <= n <= 49 and not (outside and n),
          'fixed certificate fields')
    state = 'outside_all_frusta' if outside else ('core' if n else 'no_core')
    return dict(visibility=state, core_frames=n, owner_unique=int(cert['owner_unique']),
                certificate_type=cert['type'])


def attribute(row, key, expected, ref, collision, cert):
    """Whole-path status and first event owner answer different questions."""
    check(key == ref['candidate_key'] == collision['candidate_key'], 'candidate key')
    result = truth.outcome(ref, expected)
    fixed, active = [result[k+'_status'] == 'BLOCK' for k in ('fixed', 'active')]
    touch = collision['first_touch_owner']
    event = collision['events']['penetration']
    first, interval = event['owner'], event['interval']
    block = expected == 'BLOCK'
    check(touch == collision['events']['touch']['owner'] and (fixed or active) == block
          and (interval is not None) == block and (first != 'none') == block
          and (first != 'static' or fixed) and (first != 'active' or active),
          'penetration and component disagreement')
    if block:
        check(0. <= interval[0] <= interval[1] <= 1., 'first penetration bracket')
    return dict(**result, fixed_block=fixed, active_block=active, first_touch=touch,
                first_penetration=first, first_penetration_s=interval if block else [np.nan, np.nan],
                **certificate(row, key, expected, touch, cert))


def sample(verified, folder, histories, cases, actions):
    def read(name):
        return json.loads(verified(folder/name).read_bytes())

    routes = indexed(read('audit/route.json')['records'], 'history_key')
    requests = indexed(read('actions/request.json')['requests'], 'history_key')
    physical = read('scoring/physical_truth.json')
    refs = indexed(physical['rows'], 'candidate_key')
    collisions = indexed(read('scoring/collision.json')['rows'], 'candidate_key')
    certs = indexed(read('scoring/fixed_certificate.json')['rows'], 'candidate_key')
    bank = np.load(verified(folder/'actions/candidates.npy'), allow_pickle=False)
    n = 34*len(histories)
    keys = {k for _, _, group in histories for k in group}
    check(physical['active_hz'] == 1920 and physical['static_limit_m'] == .75
          and routes.keys() == requests.keys() == {r['history'] for _, r, _ in histories}
          and keys == refs.keys() == collisions.keys() and certs.keys() <= keys
          and len(keys) == n and bank.shape == (n, 3), 'complete event')
    slots = []
    result = {}
    for j, row, group in histories:
        h = row['history']
        idx = dispatch(row, group, routes[h], requests[h])
        check(min(idx) >= 0 and max(idx) < n and np.array_equal(bank[idx], actions[j]),
              'M3 action vectors')
        slots.extend(idx)
        labels = np.select([cases['y'][j], cases['contact'][j]], ['BLOCK', 'CONTACT'],
                           default='FREE')
        result[j] = truth.stack([
            attribute(row, key, label, refs[key], collisions[key], certs.get(key))
            for key, label in zip(group, labels, strict=True)])
    check(sorted(slots) == list(range(n)), 'event bank bijection')
    return result


def collect(cases, roster, actions):
    groups = {}
    for j, i in enumerate(cases['ids']):
        row = roster['rows'][i]
        check(row['split'] == 'train' and row['protocol'] == 'diverse/HSSD'
              and row['version'] == 'SMB-r4.0' and row['family'] == f"F{cases['family'][j]}"
              and not row['cross_split_asset'] and not row['cross_split_parent'], 'train only')
        folder = Path(row['path']).parents[1]
        groups.setdefault(folder, []).append((j, row, roster['candidate_keys'][i]))
    root = next(iter(groups)).parent
    verified = truth.release(root)
    results = {}
    for folder, histories in groups.items():
        check(folder.parent == root and len(histories) in (3, 4), 'train event')
        results.update(sample(verified, folder, histories, cases, actions))
    return truth.stack([results[j] for j in range(len(cases['ids']))])


def summary(cases, use):
    def counts(*cols):
        values = (cases[k][use].tolist() for k in cols)
        return dict(Counter('/'.join(v) for v in zip(*values, strict=True)))

    return dict(n=int(use.sum()), fixed_active=counts('fixed_status', 'active_status'),
                first_touch=counts('first_touch'), first_penetration=counts('first_penetration'),
                visibility=counts('visibility'), certificate_type=counts('certificate_type'),
                first_penetration_visibility=counts('first_penetration', 'visibility'))


def report(cases):
    y, contact = cases['y'], cases['contact']
    groups = dict(all=np.ones(len(y), bool), remote=~cases['linked'])
    labels = dict(danger=y, free=~(y | contact), contact=contact)
    return {group: {prefix+label: summary(cases, mask & keep & rows[:, None])
                    for prefix, keep in [('', True), ('quiet_', cases['quiet'])]
                    for label, mask in labels.items()} for group, rows in groups.items()}


def main(out, data, panel, model):
    cases, roster, actions = inputs(out, data, panel, model)
    cases.update(collect(cases, roster, actions))
    results = report(cases)
    path = out/'cases.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **cases)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(script=digest(Path(__file__)), data=truth.DATA, panel=PANEL, model=MODEL,
                       r4=truth.R4, files={path.name: digest(path)}, results=results,
                       scope='Privileged train-side audit. Fixed and active denote whole-path '
                             'gap states. The first penetration owner comes from collision events. '
                             'Visibility concerns the fixed first-touch proxy only. Core is a '
                             'nearby measured association. No core does not imply occlusion. '
                             'Unavailable means no certificate row. Censored fixed upper bounds '
                             'and absent penetration times are NaN in the private archive.'),
                  fp, sort_keys=True, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
