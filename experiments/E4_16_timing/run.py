"""E4.16. Time of arrival vs time of observation."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np

from experiments.E2_13_delayed.run import fingerprint
from experiments.E4_02_history.analyze import check, digest, records
from experiments.E4_05_witness.probe import state
from experiments.E4_09_recheck.run import evidence, occupied
from experiments.E4_14_material.audit import _table
from . import predict, scene


def save(handle, row):
    print(json.dumps(row, allow_nan=False), file=handle, flush=True)


def experiment(private, meta, paths, histories, actions):
    frames = scene.render(meta)
    seed, world = meta['seed'], meta['world']
    hashes = [fingerprint(f) for f in frames]
    prefix = digest(''.join(hashes).encode())
    with (private/f'{seed}_{world}.npz').open('xb') as file:
        np.savez_compressed(file, **{k: np.stack([f[k] for f in frames]) for k in frames[0]})
    snap, costs = predict.write(frames)
    track, elapsed = predict.index(frames)
    start = clock()
    estimates = predict.fit(track, frames[-1]['camera_to_world'][0, 3])
    costs.update(**elapsed, fit_ns=clock()-start)
    old = snap.digest(), json.dumps(estimates)
    preds = {k: predict.read(snap, estimates, p) for k, p in paths.items()}
    for k in reversed(paths):
        check(predict.read(snap, estimates, paths[k])[0] == preds[k][0], 'proposal order')
    check(old == (snap.digest(), json.dumps(estimates)) and hashes == list(map(fingerprint, frames)),
          'input mutated')
    save(histories, dict(seed=seed, world=world, hashes=hashes, prefix=prefix, snap=old[0],
                         estimates=estimates, track=track, costs=costs, meta=meta))
    true = scene.truth(meta, paths)
    for cid, path in paths.items():
        r, timing = preds[cid]
        ev = evidence(frames, meta['solids'], r['point'], r['source'])
        peak = int(np.argmax(abs(path[:, 0]-path[0, 0])))
        relative = np.array(r['point'])
        relative[1] -= meta['velocity_y']*peak/6
        ev['at_peak'] = occupied(meta['solids'][-1], relative)
        save(actions, dict(seed=seed, world=world, cid=cid, prefix=prefix, path=path.tolist(),
                           evidence=ev, truth=state(true[cid]), true_gap=true[cid], **r, **timing))


def summarize(histories, rows):
    h = {(r['seed'], r['world']): r for r in histories}
    a = {(r['seed'], r['world'], r['cid']): r for r in rows}
    check(len(h) == len(histories) == 204 and len(a) == len(rows) == 816, 'sample count')
    buckets = defaultdict(list)
    outcomes = defaultdict(Counter)
    paths = scene.paths()
    methods = sorted(rows[0]['pred'])
    for seed in scene.SEEDS:
        for w in scene.WORLDS:
            record = h[seed, w]
            check(record['hashes'][-1] == h[seed, 'empty']['hashes'][-1], 'current view leak')
            group = 'empty' if w == 'empty' else ('blind' if w[-1] == '1' else 'main')
            for cid, path in paths.items():
                r = a[seed, w, cid]
                check(r['prefix'] == record['prefix'] and np.array_equal(path, r['path'])
                      and sorted(r['pred']) == methods and state(r['true_gap']) == r['truth'], 'row')
                check(r['v3']['decision'] in ('PASS', 'REJECT', 'UNKNOWN'), 'V3 decision')
                if group == 'blind':
                    twin = a[seed, w[:3]+'0', cid]
                    for key in ('prefix', 'v3', 'point', 'source', 'pred', 'gaps'):
                        check(twin[key] == r[key], 'future leak')
                buckets[group].append(r)
                outcomes[seed, r['prefix'], cid][r['truth']] += 1
    report = {}
    for group, sample in buckets.items():
        pairs = [(r, a[r['seed'], r['world'], r['cid'].replace('early', 'late')])
                 for r in sample if 'early' in r['cid']]
        changed = [(u, v) for u, v in pairs if u['truth'] != v['truth']]
        check(all(u['v3'] == v['v3'] for u, v in pairs), 'untimed dependence')
        t = dict(n=len(sample), changed_pairs=len(changed), methods={}, v3={})
        for label in ('FREE', 'CONTACT', 'PENETRATION'):
            t['v3'][label] = dict(Counter(r['v3']['decision'] for r in sample if r['truth'] == label))
        risk = [r for r in sample if r['truth'] == 'PENETRATION' and r['v3']['decision'] == 'PASS']
        t['stale_at_peak'] = sum(r['evidence']['before'] == 0 and r['evidence']['now'] == 0 and
                                 r['evidence']['at_peak'] == 1 for r in risk)
        for k in methods:
            table = _table(sample, k)
            table['changed_both_correct'] = sum(all(r['pred'][k] == r['truth'] for r in pair)
                                                for pair in changed)
            t['methods'][k] = table
        report[group] = t
    ceiling = sum(max(c.values()) for c in outcomes.values())
    main = report['main']
    clean = []
    for name, table in main['methods'].items():
        old = table['old_pass']
        if old['missed'] == 0 and sum(old['false_alarm'].values()) == 0:
            clean.append(name)
    return dict(groups=report, history_ceiling=ceiling, mixed=sum(len(v) > 1 for v in outcomes.values()),
                saturated_methods=clean, stop=bool(clean or not main['v3']['PENETRATION'].get('PASS', 0)))


def run(root):
    private, public = root/'private', root/'scored'
    private.mkdir()
    public.mkdir()
    paths = scene.paths()
    for p in paths.values():
        p.setflags(write=False)
    with (public/'histories.jsonl').open('x') as histories, (public/'actions.jsonl').open('x') as actions:
        for seed in scene.SEEDS:
            for world in scene.WORLDS:
                experiment(private, scene.generate(seed, world), paths, histories, actions)
            print('completed', seed, flush=True)
    result = summarize(records(public/'histories.jsonl'), records(public/'actions.jsonl'))
    (public/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
