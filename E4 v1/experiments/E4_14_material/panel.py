"""E4.14-D01. Two disjoint material windows per executed history."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import cv2
import numpy as np

from experiments.E2_13_delayed.run import fingerprint
from experiments.E4_02_history.analyze import check, digest, records
from experiments.E4_05_witness.probe import state
from experiments.E4_09_recheck.run import evidence
from experiments.E4_13_association import match
from . import compare, material, scene


def save(handle, row):
    print(json.dumps(row, allow_nan=False), file=handle, flush=True)


def mirrored(rgb, samples):
    for frame, (_, sides) in zip(rgb, samples, strict=True):
        r, c = sides[0][:2]
        s, d = sides[1][:2]
        check(np.array_equal(r, s) and np.array_equal(np.sort(831-c), np.sort(d)), 'side support')
        if not np.array_equal(frame[r, c], frame[r, 831-c]):
            return False
    return True


def clips(seed, root, output):
    index = {}
    for phase in (0, 1):
        for first in '01':
            meta = scene.generate(seed, first+'000')
            samples, hashes = material.geometry(meta, phase, root/'private')
            if first == '1' and phase:
                check(hashes == previous, 'late depth conveys length')
                continue
            previous = hashes
            for names in (None, 'AB', 'BA', 'AA'):
                clip, coverage = material.observe_clip(seed, phase, samples, names)
                key, checksum = material.store_clip(root/'clips', clip)
                info = dict(key=key, checksum=checksum, phase=phase, depth_hashes=hashes,
                            coverage=coverage, eye=clip['eye'].tolist())
                desc = None
                if names:
                    start = clock()
                    mirror = mirrored(clip['rgb'], samples)
                    patches = material.rectify(clip, samples)
                    mid = clock()
                    desc = compare.descriptors(patches)
                    end = clock()
                    info.update(mirrored=mirror, rectify_ns=mid-start, descriptor_ns=end-mid,
                                nbytes={k: v.nbytes for k, v in desc.items()})
                    with (root/'private'/f'features_{key}.npz').open('xb') as f:
                        np.savez_compressed(f, **desc)
                save(output, info)
                index[phase, first, names] = (info, desc)
            del samples
    return index


def lookup(index, world):
    # Rendering side only. The matcher sees the measurements, never these names.
    early = 'AA' if world[3] == '1' else ('AB' if world[1] == '1' else 'BA')
    late = early[::-1] if world[2] == '1' else early
    (e, a), (l, b), (eg, _), (lg, _) = [index[k] for k in (
        (0, world[0], early), (1, '0', late), (0, world[0], None), (1, '0', None))]
    keys = [x['key'] for x in (e, l, eg, lg)]
    return keys, compare.compare(a, b, e['mirrored'] or l['mirrored'])


def read(snap, lengths, wall, choices, path):
    start = clock()
    v3 = snap.query('proposal', path)
    check(v3['decision'] in ('PASS', 'REJECT', 'UNKNOWN'), 'V3')
    src = point = None
    if path[1, 1]:
        point = np.array([.15, path[1, 1], .75])
        src = match.source(snap, point, match._target_cells(path, match.Body(), .15))
        point = point.tolist()
    mid = clock()
    decisions = compare.classify(path, lengths, wall)
    pred = compare.predict(decisions, choices)
    return dict(v3=v3, center=point, source=src, decisions=decisions, pred=pred), dict(
        query_ns=mid-start, decision_ns=clock()-mid)


def history(root, meta, keys, votes, paths, histories, actions):
    seed, world = meta['seed'], meta['world']
    frames = scene.render(meta)
    hashes = list(map(fingerprint, frames))
    with (root/'private'/f'{seed}_{world}.npz').open('xb') as f:
        np.savez_compressed(f, **{k: np.stack([x[k] for x in frames]) for k in frames[0]})
    snap, costs = match.write(frames)
    start = clock()
    lengths = {k: v['length'] for k, v in match.extract(frames).items()}
    wall = float(frames[-1]['depth'][30, 40])
    costs['extract_ns'] = clock()-start
    before = snap.digest(), json.dumps([lengths, votes])
    args = (snap, lengths, wall, votes['choices'])
    preds = {k: read(*args, path) for k, path in paths.items()}
    for k in reversed(paths):
        check(read(*args, paths[k])[0] == preds[k][0], 'candidate order')
    check(before == (snap.digest(), json.dumps([lengths, votes])) and
          hashes == list(map(fingerprint, frames)), 'mutation')
    save(histories, dict(seed=seed, world=world, hashes=hashes, keys=keys, wall=wall,
                         lengths=lengths, votes=votes, costs=costs, snapshot=before[0],
                         clearances=scene.clearances(meta), meta=meta))
    gaps = scene.truth(meta, paths)
    for k, path in paths.items():
        pred, timing = preds[k]
        ev = evidence(frames, meta['solids'], pred['center'], pred['source']) if pred['center'] else None
        save(actions, dict(seed=seed, world=world, cid=k, path=path.tolist(), evidence=ev,
                           truth=state(gaps[k]), true_gap=gaps[k], **pred, **timing))


def summarize(public):
    from .audit import score
    rows = records(public/'actions.jsonl')
    stats = score(rows)
    clips_meta = records(public/'clips.jsonl')
    keys = {c['key'] for c in clips_meta}
    check(len(keys) == len(clips_meta) == 144, 'clip count')
    histories = records(public/'histories.jsonl')
    index = {(h['seed'], h['world']): h for h in histories}
    check(len(index) == len(histories) == 192, 'history count')
    for (seed, world), h in index.items():
        twin = index[seed, world[:2]+str(1-int(world[2]))+world[3]]
        check(h['hashes'] == twin['hashes'] and h['keys'][0] == twin['keys'][0]
              and h['keys'][2:] == twin['keys'][2:] and set(h['keys']) <= keys, 'geometry shortcut')
        if world[-1] == '1':
            check(h['keys'] == twin['keys'] and h['votes']['mirrored'], 'blind shortcut')
    main = [r for r in rows if r['world'][-1] == '0']
    risk = [r for r in main if r['v3']['decision'] == 'PASS' and r['truth'] == 'PENETRATION']
    gains = {name: sum(r['pred'][name] == 'PENETRATION' for r in risk) -
             sum(r['pred'][name] == 'PENETRATION' for r in main
                 if r['v3']['decision'] == 'PASS' and r['truth'] != 'PENETRATION') for name in stats['main']}
    correct_match = sum(r['decisions'][int(r['world'][2])] == r['truth'] for r in main)
    ceiling = sum(len(set(r['decisions'])) > 1 for r in risk)
    eligible = bool(correct_match == len(main) and ceiling and max(gains.values()) < len(risk))
    return dict(**stats, eligible=eligible, old_risk=len(risk), oracle_correct=correct_match,
                resolvable=ceiling, net=gains, clips=len(keys))


def run(root):
    cv2.setNumThreads(1)
    public = root/'scored'
    for p in (public, root/'private', root/'clips'):
        p.mkdir()
    paths = scene.paths()
    for p in paths.values():
        p.setflags(write=False)
    with (public/'actions.jsonl').open('x') as actions, (public/'histories.jsonl').open('x') as histories, (
            public/'clips.jsonl').open('x') as output:
        for seed in scene.SEEDS:
            index = clips(seed, root, output)
            for world in scene.WORLDS:
                history(root, scene.generate(seed, world), *lookup(index, world), paths, histories, actions)
            print('completed', seed, flush=True)
    result = summarize(public)
    (public/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
