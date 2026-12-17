"""Verify private GPU inputs, then export a recount without poses or point coordinates."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, digest
from wms.spatial import Body, distances
from . import gpu, panel


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_paths(paths, wms):
    # The saved camera looks down -Z. The recorded OpenCV camera looks down +Z.
    cv = wms @ np.diag([1., -1., -1., 1.])
    check(np.array_equal(paths, panel.proposals(cv)), 'paths')


def verify(base, row, sweep):
    data, sha = gpu._read(base/(row['key']+'.npz'))
    check(sha == row['sha256'] == sweep['sha256'] and row['key'] == sweep['key'], 'pair')
    counts = np.array(sweep['valid_counts'])
    gaps = np.array(sweep['gaps'], dtype=float)
    pixels = np.array(sweep['pixels'], dtype=float)
    gaps[:, counts == 0] = np.inf
    pixels[:, counts == 0] = -1
    repack = gpu._pack((gaps, pixels.astype(np.int64), counts))
    check(all(repack[k] == sweep[k] for k in repack), 'digest')
    check(np.flatnonzero(counts == 0).tolist() == row['empty_frames'], 'empty')
    if row['key'] == 's00_w0':
        rev = sweep['reverse']
        check(rev['same'] and rev['frame_sha256'] == repack['frame_sha256'], 'reverse')
    paths = data.pop('paths')
    check_paths(paths, data['camera_to_world'][-1])
    error = 0.
    for j, n in enumerate(counts):
        frame = {k: a[j] for k, a in data.items()}
        xyz, u, v, _ = panel.project(frame)
        check(len(xyz) == n and frame['valid'].sum() == row['valid'][j], 'pixels')
        if n == 0:
            continue
        ids = 80*v+u
        for i, path in enumerate(paths):
            gap = distances(xyz, path, Body.half)-Body.radius
            hit = np.flatnonzero(ids == pixels[i, j])
            check(len(hit) == 1 and np.isfinite(gap).all(), 'witness')
            error = max(error, abs(gap.min()-gaps[i, j]), abs(gap[hit[0]]-gaps[i, j]))
            check((gap.min() < -.001) == (gaps[i, j] < -.001), 'threshold')
    check(error <= 1.e-9, 'gap mismatch')
    return float(error)


def clean(r, g):
    def arm(a):
        if a is None:
            return None
        return dict(decisions=[d['decision'] for d in a['answers']],
                    resets=len(a['resets']), peak=a['peak'], write_ns=a['write_ns'],
                    query_ns=a['query_ns'], snapshot=a['snapshot'])
    return dict(key=r['key'], sha256=r['sha256'], flat=r['flat'], empty_frames=r['empty_frames'],
                past=r['past']['state'], labels=[l['state'] for l in r['labels']],
                truth_gaps=[l['gap_m'] for l in r['labels']], grid_gaps=r['grid']['gaps'],
                index=r['index'], dense=g['gaps'], v1=arm(r['v1']), v3=arm(r['v3']))


def array(x):
    a = np.asarray(x, dtype=float)
    check(a.shape == (16, 13) and not np.isinf(a).any(), 'gaps')
    return np.where(np.isnan(a), np.inf, a)


def select(index, passed):
    x = array(index)
    shared = int(np.argmax(((x < -.001) & passed[:, None]).sum(axis=0)))
    return np.where(np.isfinite(x.min(1)), x.argmin(1), -1), shared


def reasons(r):
    past = r['past']
    if past in ('UNKNOWN', 'PENETRATION'):
        return ['prefix_outside' if past == 'UNKNOWN' else 'prefix_pen']*16
    check(past in ('CONTACT', 'FREE'), 'prefix')
    return ['candidate_outside' if y == 'UNKNOWN' else 'valid' for y in r['labels']]


def score_window(r, arm):
    state = r[arm]
    if state is None:
        return []
    decisions = np.asarray(state['decisions'])
    check(decisions.shape == (16,) and np.isin(decisions, ['PASS', 'REJECT', 'UNKNOWN']).all(), 'decision')
    passed = decisions == 'PASS'
    choices, shared = select(r['index']['gaps'], passed)
    dense = array(r['dense'])
    check(np.all(array(r['index']['gaps']) >= dense-1e-9), 'index subset')
    w = dense < -.001
    valid = np.array(reasons(r)) == 'valid'
    target = valid & passed & (np.array(r['labels']) == 'PENETRATION')
    oracle = int(w[target].sum(0).argmax())
    out = []
    for i, y in enumerate(r['labels']):
        if not valid[i]:
            continue
        check(y in ('FREE', 'CONTACT', 'PENETRATION'), 'label')
        gap = r['truth_gaps'][i]
        grid = r['grid_gaps'][i]
        k = int(choices[i])
        out.append(dict(key=r['key'], i=i, angle=45*(i//2), length=(.45, .90)[i % 2],
                        truth=y, gap=gap, decision=str(decisions[i]), deep=y == 'PENETRATION' and gap < -.05,
                        current=bool(w[i, -1]), past_only=bool(w[i, :-1].any() and not w[i, -1]),
                        none=not w[i].any(), full=bool(w[i].any()), grid=grid is not None and grid < -.001,
                        index_single=bool(k >= 0 and w[i, k]), index_shared=bool(w[i, shared]),
                        oracle_shared=bool(w[i, oracle]), chosen=k, shared=shared, oracle=oracle))
    return out


def counts(rows):
    return dict(n=len(rows), **{k: sum(x[k] for x in rows) for k in (
        'deep', 'current', 'past_only', 'none', 'full', 'grid', 'index_single', 'index_shared', 'oracle_shared')})


def summarize(rows):
    scenes = {}
    for i in range(44):
        name = f's{i:02d}'
        group = [x for x in rows if x['key'].startswith(name+'_')]
        bad = counts([x for x in group if x['truth'] == 'PENETRATION' and x['decision'] == 'PASS'])
        scenes[name] = dict(valid=len(group), missed=bad)
    delta = [(v['missed']['oracle_shared']-v['missed']['index_shared'])/v['valid']
             for v in scenes.values() if v['valid']]
    interval = mean = None
    if delta:
        check(min(delta) >= 0., 'oracle')
        boot = np.random.default_rng(417).choice(delta, (10000, len(delta))).mean(1)
        interval = np.percentile(boot, [2.5, 97.5]).tolist()
        mean = float(np.mean(delta))
    table = {}
    for truth in ('PENETRATION', 'FREE', 'CONTACT'):
        sub = [x for x in rows if x['truth'] == truth]
        table[truth] = {'all': counts(sub)}
        for d in ('PASS', 'REJECT', 'UNKNOWN'):
            table[truth][d] = counts([x for x in sub if x['decision'] == d])
    missed = table['PENETRATION']['PASS']
    return dict(valid=len(rows), scenes=len(delta), by_scene=scenes, delta=mean, interval=interval,
                table=table, stop=interval is None or interval[0] <= 0 or
                missed['index_single'] == missed['full'])


def aggregate(records):
    check([r['key'] for r in records] == [f's{i:02d}_w{j}' for i in range(44) for j in range(4)], 'keys')
    for r in records:
        check(r['v1'] is not None and (r['v3'] is not None) == (r['flat'] and not r['empty_frames']), 'arm')
        check(len(r['labels']) == len(r['truth_gaps']) == len(r['grid_gaps']) == 16, 'labels')
    result = dict(eligibility=Counter(x for r in records for x in reasons(r)),
                  flat=sum(r['flat'] for r in records), empty=sum(len(r['empty_frames']) for r in records),
                  index_bytes=max(r['index']['bytes'] for r in records),
                  median_index_ns=float(np.median([r['index']['elapsed_ns'] for r in records])))
    for arm in ('v1', 'v3'):
        subset = [r[arm] for r in records if r[arm] is not None]
        rows = [x for r in records for x in score_window(r, arm)]
        result[arm] = dict(windows=len(subset), resets=sum(x['resets'] for x in subset),
                           peak=max((x['peak'] for x in subset), default=None),
                           **{field: float(np.median([x[field] for x in subset])) if subset else None
                              for field in ('write_ns', 'query_ns')}, **summarize(rows))
    return result


def main(base, cuda, dest):
    stats = json.loads((cuda/'gpu.json').read_text())
    check(stats['precision'] == 'float64' and stats['reverse_equal'] and
          stats['dense_sha256'] == digest((cuda/'dense.jsonl').read_bytes()), 'GPU')
    dest.mkdir()
    errors = []
    records = []
    with (dest/'records.jsonl').open('x') as f:
        for r, g in zip(read(base/'scored/windows.jsonl'), read(cuda/'dense.jsonl'), strict=True):
            errors.append(verify(base/'rays', r, g))
            record = clean(r, g)
            print(gpu._json(record), file=f)
            records.append(record)
    result = aggregate(records)
    check(stats['empty_frames'] == result['empty'], 'empty count')
    for name, value in [('summary', result), ('verification', dict(max_error_m=max(errors), errors_m=errors))]:
        with (dest/(name+'.json')).open('x') as f:
            print(json.dumps(value, indent=2, allow_nan=False), file=f)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        folder = Path(sys.argv[1])
        check(aggregate(read(folder/'records.jsonl')) == json.loads((folder/'summary.json').read_text()), 'recount')
        print('recount OK')
    else:
        main(*(Path(x) for x in sys.argv[1:]))
