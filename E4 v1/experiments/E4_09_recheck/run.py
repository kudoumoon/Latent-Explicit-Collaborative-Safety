"""E4.09 blind prediction, then independent current and historical truth evaluation."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E2_13_delayed.run import fingerprint
from experiments.E4_02_history.analyze import check, digest, records
from experiments.E4_05_witness.probe import state
from . import scene
from .mechanism import write, build_index, predict

PEN = 'PENETRATION'


def occupied(solids, point):
    return int(any(np.all(np.asarray(b[:3]) <= point) and np.all(point <= b[3:]) for b in solids))


def evidence(frames, solids, point, source):
    """Labels are computed after the prediction API has returned."""
    p = np.asarray(point)
    now = occupied(solids[-1], p)
    if source is None:
        return dict(now=now, before=None, status='missing', margin=None)
    t = source['tick']
    check(0 <= t < len(frames), 'source tick')
    f = frames[t]
    k, pose = f['K'], f['camera_to_world']
    x, y, z = (p-pose[:3, 3]) @ pose[:3, :3]
    check(-z > .05, 'behind sensor')
    u = int(np.rint(k[0, 2]+k[0, 0]*x/(-z)))
    v = int(np.rint(k[1, 2]-k[1, 1]*y/(-z)))
    check(0 <= u < 80 and 0 <= v < 60 and v*80+u == source['pixel'] and f['valid'][v, u],
          'source pixel')
    margin = float(f['depth'][v, u]+z)
    check(margin >= .01, 'source depth support')
    before = occupied(solids[t], p)
    status = 'originally_occupied' if before else 'stale' if now else 'still_free'
    return dict(now=now, before=before, status=status, margin=margin)


def rank(scores):
    if None in scores:
        return 'unknown'
    if scores[0] == scores[1]:
        return 'tie'
    return 'near' if scores[0] > scores[1] else 'far'


def score(rows):
    key = lambda r: (r['seed'], r['world'], r['cid'])
    lookup = {key(r): r for r in rows}
    check(len(lookup) == len(rows) == 240 and set(lookup) ==
          set(product(scene.SEEDS, scene.WORLDS, scene.paths())), 'complete sample')
    panel = [r for r in rows if r['world'] in ('A', 'B')]
    check(len(panel) == 48 and all(sum(r['bits']) == 1 and r['truth'] == PEN for r in panel),
          'crossed labels')
    valid = []
    for seed in scene.SEEDS:
        group = [r for r in panel if r['seed'] == seed]
        check([lookup[seed, w, c]['bits'] for w, c in product(('A', 'B'), ('plus', 'minus'))]
              == [[1, 0], [0, 1], [0, 1], [1, 0]], 'reversal')
        if all(r['v3']['decision'] == 'PASS' and all(e['before'] == 0 for e in r['evidence'])
               for r in group):
            valid.append(seed)
    equiv = defaultdict(list)
    for r in rows:
        equiv[r['prefix'], tuple(map(tuple, r['path']))].append(r)

    def ceiling(items, label):
        return sum(max(Counter(label(r) for r in group).values()) for group in items)

    upper = dict(risk=ceiling(equiv.values(), lambda r: r['truth'] == PEN),
                 pair=ceiling(equiv.values(), lambda r: tuple(r['bits'])))
    check(all(len({lookup[s, w, c]['prefix'] for w in ('both', 'blind_A', 'blind_B')}) == 1
              for s, c in product(scene.SEEDS, scene.paths())), 'blind pair identity')
    controls = ('age', 'surface', 'near', 'far')
    results = {}
    for arm in [*controls, *rows[0]['alarms']]:
        def guess(r):
            if arm in ('age', 'surface'):
                return rank(r[arm])
            if arm in ('near', 'far'):
                return arm
            return rank(r['alarms'][arm])

        counts = Counter()
        for r in panel:
            g = guess(r)
            outcome = g if g in ('tie', 'unknown') else 'hit' if g == rank(r['bits']) else 'wrong'
            counts[outcome] += 1
        complete = [s for s in scene.SEEDS if all(guess(r) == rank(r['bits'])
                    for r in panel if r['seed'] == s)]
        d = dict(ranking=counts, full_layouts=complete, valid_layouts=sorted(set(complete)&set(valid)))
        results[arm] = d
        if arm in controls:
            continue
        confusion = {k: Counter('alert' if any(r['alarms'][arm]) else 'silent'
                                for r in rows if r['truth'] == k) for k in ('FREE', 'CONTACT', PEN)}
        joint = sum(r['alarms'][arm] == r['bits'] for r in rows)
        risk = sum(bool(any(r['alarms'][arm])) == (r['truth'] == PEN) for r in rows)
        check(joint <= upper['pair'] and risk <= upper['risk'], 'observable ceiling')
        d.update(confusion=confusion, pair=joint, risk=risk,
                 saturated=bool(valid) and d['valid_layouts'] == valid
                 and joint == upper['pair'] and risk == upper['risk'])
    return dict(n=len(rows), crossed=len(panel), valid=valid, arms=results, ceilings=upper,
                equivalence_sizes=Counter(str(len(v)) for v in equiv.values()),
                status=Counter(e['status'] for r in rows for e in r['evidence']),
                v3={k: Counter(r['v3']['decision'] for r in rows if r['truth'] == k)
                    for k in ('FREE', 'CONTACT', PEN)},
                stop_gpu=not valid or any(r.get('saturated') for r in results.values()))


def run(root):
    public, private = root/'scored', root/'private'
    public.mkdir()
    private.mkdir()
    paths = scene.paths()
    for p in paths.values():
        p.setflags(write=False)
    with (public/'actions.jsonl').open('x') as actions, (public/'histories.jsonl').open('x') as histories:
        for seed in scene.SEEDS:
            final = None
            for w in scene.WORLDS:
                meta = scene.generate(seed, w)
                frames = scene.render(meta)
                check(all(np.isfinite(v).all() for f in frames for v in f.values()), 'sensor')
                hashes = list(map(fingerprint, frames))
                identity = (meta['poses'], meta['pitch'], hashes[-1])
                if final is None:
                    final = identity
                check(identity == final, 'matched terminal view')
                file = private/f'{seed}_{w}.npz'
                with file.open('xb') as handle:
                    np.savez_compressed(handle, **{k: np.stack([f[k] for f in frames]) for k in frames[0]})
                with np.load(file, allow_pickle=False) as data:
                    copied = dict(data)
                check([fingerprint({k: v[i] for k, v in copied.items()}) for i in range(13)] == hashes,
                      'private archive')
                snapshot, costs = write(frames)
                index, extra = build_index(frames)
                before = snapshot.digest()
                predictions = {k: predict(snapshot, index, p) for k, p in paths.items()}
                for k in reversed(paths):
                    check(predict(snapshot, index, paths[k])[0] == predictions[k][0], 'candidate order')
                check(snapshot.digest() == before and hashes == list(map(fingerprint, frames)), 'mutation')
                prefix = digest(''.join(hashes).encode())
                history = dict(meta=meta, hashes=hashes, prefix=prefix, snapshot=before,
                               costs={**costs, **extra}, pointers=index.tolist(),
                               archive=file.name, sha256=digest(file.read_bytes()))
                print(json.dumps(history, allow_nan=False), file=histories, flush=True)
                labels = scene.truth(meta, paths)
                for k, p in paths.items():
                    pred, times = predictions[k]
                    checks = [evidence(frames, meta['solids'], point, src)
                              for point, src in zip(pred['centers'], pred['sources'], strict=True)]
                    bits = [e['now'] for e in checks]
                    row = dict(seed=seed, world=w, cid=k, prefix=prefix, path=p.tolist(),
                               truth=state(labels[k]), true_gap=labels[k], bits=bits,
                               evidence=checks, **pred, **times)
                    print(json.dumps(row, allow_nan=False), file=actions, flush=True)
            print('completed', seed, flush=True)
    report = score(records(public/'actions.jsonl'))
    (public/'summary.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
