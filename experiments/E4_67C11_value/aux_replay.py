"""A4. Evaluation-only calibration sensitivity on the 212 development singles.

The two commands run in separate jobs. Only score can use the issued A1 table.
No model, new reference, original source camera, or training interface is used.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import resource
from time import perf_counter

if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np

from wms.safemove import require
from .calibration import A0_DONE, TOL
from .intake import digest, dump, load
from .points import audit
from .v3_adapter import replay
from .visibility import limits


# Issued done.json digests from A0/A1/A2/A3 runs.csv.
PARENTS = dict(a0=A0_DONE, a3='12e5850bb6b1e859fd74ac15cec6d4c0c97e3e6206b4fdfaabe93e6157ba55b6')
ORIGINAL = dict(geometry='6933ba2363d6e6f801d81674241035c14abdc4d82123ddb1c3be45c8cc5ba336',
                points='714635eea8bb793dd98260d483a569dc728c3e328fdc5e2551bd94aec60c5208',
                bounds='b31f2e9d1e699a0a9a69678a8c94325d475f95c85e65300aaad6bd2b3a19b164')
AUDIT = '068d5342ef08e019bc586ad0b291b0b5498cbd2e7bef04c8c19e4d577a909b01'
SCOPE = 'C11-A4-evaluation-only'
METHODS = ('last', 'v3', 'current', 'any_old')
RAW = dict(geometry=('v3', 'last', 'v3_log', 'last_log'), points=('points',),
           bounds=('bounds', 'bounds_log'))


def checked_json(path, expected):
    require(digest(path) == expected, 'digest mismatch '+path.name)
    return json.loads(path.read_bytes())


def archive(folder, pin):
    require((folder/'exit').read_text().strip() == '0', 'failed parent')
    meta = checked_json(folder/'done.json', pin)
    if 'summary' in meta:
        require(digest(folder/'summary.json') == meta['summary'], 'summary digest')
    return meta, checked_json(folder/'private.json', meta['index'])


def match(i, entry, axis):
    prior = entry['calibration']
    require(entry['split'] == 'dev' and entry['protocol'] == 'main' and entry['actions'] == 1
            and i == axis['index'] and entry['sha'] == axis['input_sha']
            and entry['group'][0] == axis['source'] and axis['prior'] == prior['mode']
            and axis['reason'] is None, 'A0/A3 identity')
    up = np.asarray(axis['up'], float)
    require(up.shape == (3,) and abs(np.linalg.norm(up)-1) <= 1e-6, 'A3 unit up')
    if axis['source'] == 'U':
        require(axis['mode'] == 'registered_ue' and prior['mode'] == 'cv_registered'
                and prior['up'] == axis['up'] == [0., -1., 0.], 'changed UE registration')
    else:
        require(axis['mode'] == 'source_pose' and 0 <= axis['relative_pose_error'] <= TOL
                and len(axis['metadata_sha']) == 64, 'source calibration')
        if axis['prior'] == 'plan_constrained':
            angle = 2*np.arcsin(min(1., np.linalg.norm(up-prior['up'])/2))
            require(abs(angle-axis['angle_to_prior_rad']) <= 1e-12, 'plan angle')
        else:
            require(axis['prior'] == 'unidentified' and prior['up'] is None, 'unsupported prior')


def roster(a0, a3):
    _, entries = archive(a0, PARENTS['a0'])
    meta, axes = archive(a3, PARENTS['a3'])
    require(meta['parent'] == A0_DONE and meta['scope'] == 'independent_scoring_only',
            'A3 provenance')
    selected = [i for i, r in enumerate(entries) if r['protocol'] == 'main' and r['actions'] == 1]
    require(len(entries) == len({r['trial'] for r in entries}) == 482 and len(selected) == 212
            and Counter(a['prior'] for a in axes) == dict(cv_registered=30, plan_constrained=66,
                                                         unidentified=116), 'census')
    for i, axis in zip(selected, axes, strict=True):
        match(i, entries[i], axis)
    return entries, axes


def measure(x, up):
    """Run the four unchanged, read-only numerical passes in the same worker."""
    result, times = {}, {}
    for key in ('v3', 'last', 'points', 'bounds'):
        start = perf_counter()
        if key == 'points':
            result[key] = audit(x, up, 'main')
        elif key == 'bounds':
            detail = limits(x, up, 'main')
            result[key] = detail.pop('rows')
            result['bounds_log'] = detail
        else:
            result[key+'_log'], result[key] = replay(
                x, up_cv=up, protocol='main', archived=True, current_only=key == 'last')
        require(len(result[key]) == 1, 'single proposal')
        times[key] = perf_counter()-start
    return result, times


def run_one(out, a0, entry, axis):
    started = perf_counter()
    i, up = axis['index'], axis['up']
    x = load(a0, entry)
    height = float(np.max(abs(x['camera_cv'][:, :3, 3] @ up)))
    dz = float(np.max(abs(x['request_cv'][..., :3, 3] @ up)))
    if axis['mode'] == 'source_pose':
        require(abs(height-axis['max_height_m']) <= 1e-12, 'source height')
    raw, times = measure(x, up)
    times.update(total=perf_counter()-started,
                 peak_worker_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    name = f'{i:04d}.json'
    sha = dump(out/name, dict(index=i, input_sha=entry['sha'], arrays=entry['arrays'],
                              axis=axis, height=height, path_dz=dz, raw=raw, times=times))
    return dict(index=i, name=name, sha=sha)


def seal(out, a0, a3):
    entries, axes = roster(a0, a3)
    index = {}
    with ProcessPoolExecutor(4) as workers:
        jobs = {workers.submit(run_one, out, a0, entries[a['index']], a): a['index'] for a in axes}
        for task in as_completed(jobs):
            i = jobs[task]
            try:
                index[i] = task.result()
            except Exception as exc:
                dump(out/f'{i:04d}.error', dict(index=i, error=repr(exc)))
                for other in jobs:
                    other.cancel()
                raise
            if len(index) % 10 == 0:
                print('A4', len(index), len(axes), flush=True)
    records = [index[a['index']] for a in axes]
    require(all(digest(out/r['name']) == r['sha'] for r in records), 'seal re-read')
    dump(out/'done.json', dict(scope=SCOPE, parents=PARENTS, rows=len(records),
                               index=dump(out/'private.json', records)))


def sealed_rows(folder, pin, entries, axes):
    meta, index = archive(folder, pin)
    require(meta['scope'] == SCOPE and meta['parents'] == PARENTS
            and meta['rows'] == len(index) == len(axes), 'A4 seal')
    rows = []
    for r, axis in zip(index, axes, strict=True):
        i = axis['index']
        require(r['index'] == i and r['name'] == f'{i:04d}.json', 'seal order')
        data = checked_json(folder/r['name'], r['sha'])
        require(data['index'] == i and data['axis'] == axis and data['input_sha'] == entries[i]['sha']
                and data['arrays'] == entries[i]['arrays'], 'seal identity')
        rows.append(data)
    return rows


def previous(folders, entries, axes):
    """Read only the 212 selected per-request files from the three unlabeled archives."""
    records = [{} for _ in axes]
    for key, folder in zip(ORIGINAL, folders, strict=True):
        meta, index = archive(folder, ORIGINAL[key])
        require(meta['mode'] == key and meta['parent'] == A0_DONE
                and meta['rows'] == len(index) == len(entries), 'original archive')
        for raw, axis in zip(records, axes, strict=True):
            i = axis['index']
            record = index[i]
            require(record['name'] == f'{i:04d}.json', 'original order')
            data = checked_json(folder/record['name'], record['sha'])
            require(data['input_sha'] == record['input_sha'] == entries[i]['sha'], 'original input')
            raw.update({k: data[k] for k in RAW[key]})
    return records


def differences(out, rows, originals):
    changes = []
    conflicts = []
    for data, old in zip(rows, originals, strict=True):
        new = data['raw']
        require(new.keys() == old.keys(), 'raw pass mismatch')
        changed = sorted(k for k in old if new[k] != old[k])
        changes.append(changed)
        if changed and data['axis']['mode'] == 'registered_ue':
            conflicts.append(dict(index=data['index'], fields=changed, original=old, auxiliary=new))
    if conflicts:
        dump(out/'conflicts.json', conflicts)
        raise ValueError('UE reproduction mismatch')
    return changes


def coverage(raw):
    from .coverage_score import decompose

    v, last, b = (raw[k][0] for k in ('v3', 'last', 'bounds'))
    start = raw['bounds_log']['start']
    if start:
        require(raw['bounds_log']['terminal_blind']['z_m'] < .05, 'terminal blind')
    if not last['unsupported']:
        require(last['missing'] >= 1 and last['decision'] != 'PASS', 'last frame bound')
    if v['unsupported'] or b['unsupported']:
        return dict(applicable=False)
    extra = b['extra']
    require(b['required'] == v['required'], 'A2 required')
    return dict(applicable=True, loss=decompose(start, extra, v), missing=v['missing'],
                start_unseen=start['union']['seen'] < start['cells'],
                start_gap=start['union']['clear'] < start['cells'],
                no_extra=not extra['cells'], extra_unseen=extra['union']['seen'] < extra['cells'],
                extra_gap=extra['union']['clear'] < extra['cells'])


def join(entry, data, old, changes, issued):
    from .audit_score import facts

    refs = [dict(status=issued['y'])]
    require(facts(entry, old, old, refs) == [issued], 'issued A1 mismatch')
    axis, new = data['axis'], data['raw']
    (row,) = facts(dict(entry, calibration=dict(mode=axis['mode'])), new, new, refs)
    before, after = coverage(old), coverage(new)
    return dict(row, index=data['index'], prior=axis['prior'], camera_source=axis['source'],
                raw_changed=changes, original={k: issued[k] for k in METHODS},
                previous_coverage=before, coverage=after,
                coverage_changed=before != after, evidence_changed=issued['evidence'] != row['evidence'],
                states_changed=old['v3_log']['state'] != new['v3_log']['state'])


def panel(rows):
    from .audit_score import change, split, summarize
    from .coverage_score import summary

    labels = {}
    for y, group in split(rows, 'y').items():
        pairs = [dict(r, **{'original_'+k: r['original'][k] for k in METHODS}) for r in group]
        goal = 'REJECT' if y == 'BLOCK' else 'PASS'
        labels[y] = dict(
            decisions=summarize(group),
            physical=Counter(r['physical'] or 'NA' for r in group),
            original_to_aux={k: change(pairs, 'original_'+k, k, goal) for k in METHODS},
            coverage=summary([dict(r['coverage'], scene=r['scene']) for r in group]),
            original_coverage=summary([dict(r['previous_coverage'], scene=r['scene']) for r in group]))
    return dict(n=len(rows), labels=labels, raw_equal=sum(not r['raw_changed'] for r in rows),
                raw_changed=Counter(k for r in rows for k in r['raw_changed']),
                coverage_changed=sum(r['coverage_changed'] for r in rows),
                evidence_changed=sum(r['evidence_changed'] for r in rows),
                states_changed=sum(r['states_changed'] for r in rows),
                decisions_changed={k: sum(r[k] != r['original'][k] for r in rows) for k in METHODS})


def score(out, a0, a3, sealed, pin, geometry, points, bounds, audit1):
    entries, axes = roster(a0, a3)
    rows = sealed_rows(sealed, pin, entries, axes)
    originals = previous((geometry, points, bounds), entries, axes)
    changes = differences(out, rows, originals)

    # This is the first access to any scored row. No release references are read.
    meta, issued = archive(audit1, AUDIT)
    require(meta['parents'] == [A0_DONE, ORIGINAL['geometry'], ORIGINAL['points']]
            and len(issued) == 8402 and [(r['trial'], r['idx']) for r in issued] ==
            [(r['trial'], j) for r in entries for j in range(r['actions'])], 'A1 pairing')
    labels = {r['trial']: r for r in issued if r['protocol'] == 'single'}
    require(Counter(r['y'] for r in labels.values()) == dict(BLOCK=69, FREE=136, CONTACT=7),
            'A1 single census')
    results = []
    for row, old, diff in zip(rows, originals, changes, strict=True):
        entry = entries[row['index']]
        results.append(join(entry, row, old, diff, labels[entry['trial']]))

    from .audit_score import split
    stats = dict(all_single=panel(results),
                 by_prior={k: panel(v) for k, v in split(results, 'prior').items()},
                 by_camera_source={k: panel(v) for k, v in split(results, 'camera_source').items()},
                 max_height_m=max(r['height'] for r in rows), max_path_dz_m=max(r['path_dz'] for r in rows),
                 shared_peak_worker_kib=max(r['times']['peak_worker_kib'] for r in rows),
                 seconds_p50_p95_max={k: np.quantile([r['times'][k] for r in rows], [.5, .95, 1.]).tolist()
                                      for k in ('v3', 'last', 'points', 'bounds', 'total')})
    dump(out/'done.json', dict(scope=SCOPE, parents=dict(PARENTS, **ORIGINAL, audit1=AUDIT, seal=pin),
                               index=dump(out/'private.json', results),
                               summary=dump(out/'summary.json', stats)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True)
    for function in (seal, score):
        sub = stages.add_parser(function.__name__)
        sub.set_defaults(function=function)
        for arg in ('out', 'a0', 'a3'):
            sub.add_argument(arg, type=Path)
        if function is score:
            sub.add_argument('sealed', type=Path)
            sub.add_argument('pin', help='externally recorded SHA-256 of seal done.json')
            for arg in ('geometry', 'points', 'bounds', 'audit1'):
                sub.add_argument(arg, type=Path)
    args = vars(parser.parse_args())
    args.pop('function')(**args)
