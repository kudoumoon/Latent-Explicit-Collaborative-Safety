"""Audit the action-independent and action-selected one-view policies on replay copies."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_17_trajectory import inputs, panel, sensor
from experiments.E4_23_view.audit import REF, check, digest, records, summarize, yaw_bank


def choose(r):
    return min(range(8), key=lambda j: (r['remaining'][j], j != r['facing'], j))


def simulate(item, rows, source, root, maps, selected, hashes):
    key = item['key']
    seq, j = int(key[1:3]), int(key[-1])
    scene = list(selected)[seq]
    info, pose, k, t = inputs.camera(root, selected[scene], scene, hashes)
    ids = inputs.windows(len(pose))[j]
    positions = pose[ids[0]:ids[-1]+1, :3, 3]
    file = source/(key+'.npz')
    check(digest(file.read_bytes()) == item['sha256'], 'archive')
    with np.load(file, allow_pickle=False) as archive:
        paths = archive['paths']
        frames = [{name: archive[name][i] for name in archive.files if name != 'paths'}
                  for i in range(13)]
    check(np.array_equal(paths, panel.proposals(pose[ids[-1]])), 'paths')
    old = panel.remember(frames, positions, t[ids], paths, 'v1')
    check(old['snapshot'] == item['v1']['snapshot'] and
          [a['decision'] for a in old['answers']] == item['v1']['decisions'], 'V1 replay')
    terminal = frames[-1]['camera_to_world']
    views = yaw_bank(terminal[:3, :3])
    extended = np.vstack((positions, np.repeat(positions[-1:], 4, axis=0)))
    seconds = np.append(t[ids], t[ids[-1]]+1.)
    found = {r['candidate']: dict(key=key, candidate=r['candidate'], facing=r['facing'],
                                 geometric=choose(r), results=[]) for r in rows}
    scene_data = inputs.regions(maps, scene, info['region'], hashes)
    for angle, rotation in enumerate(views):
        cv = pose[ids[-1]].copy()
        cv[:3, :3] = rotation @ np.diag([1., -1., -1.])
        frame = sensor.measure(*scene_data, cv, k[ids[-1]])
        if angle == 0:
            check(all(np.array_equal(frame[x], frames[-1][x]) for x in frame), 'zero yaw')
        result = panel.remember(frames+[frame], extended, seconds, paths, 'v1')
        for r in rows:
            i = r['candidate']
            ans = result['answers'][i]
            remaining = r['remaining'][angle]
            check(ans['missing'] is None or ans['missing'] >= remaining, 'optimistic bound')
            check(not remaining or ans['decision'] != 'PASS', 'unexpected pass')
            found[i]['results'].append(dict(angle=angle*45, predicted_missing=remaining,
                                            missing=ans['missing'], decision=ans['decision'],
                                            reason=ans['reason'], valid=int((frame['valid'] & (frame['depth'] > .05)).sum())))
    return list(found.values())


def stats(rows, tested):
    results = {(x['key'], x['candidate']): x for x in tested}
    totals = {p: Counter() for p in ('none', 'zero', 'facing', 'geometric', 'any_pass')}
    for r in rows:
        if r['reason'] != 'valid' or r['v1'] != 'UNKNOWN':
            continue
        x = results.get((r['key'], r['candidate']))
        for p, counts in totals.items():
            if not x or p == 'none':
                y = 'UNKNOWN'
            elif p == 'any_pass':
                y = 'PASS' if any(z['decision'] == 'PASS' for z in x['results']) else 'NO_PASS'
            else:
                index = 0 if p == 'zero' else x[p]
                y = x['results'][index]['decision']
            counts[r['truth']+'_'+y] += 1
    check(all(sum(c.values()) == 2645 for c in totals.values()), 'totals')
    return dict(policies=totals, free_difference=totals['any_pass']['FREE_PASS']-
                totals['geometric']['FREE_PASS'])


def run(dest):
    dest.mkdir()
    source, root, maps, prior = [Path(os.environ[x]) for x in ('RAYS', 'INPUTS', 'MAPS', 'PRIOR')]
    path = prior/'scored/visibility.jsonl'
    check(digest(path.read_bytes()) == '59364029fa73845ce643dc829baac7c501d42bac2089da92e2333f2d6898cc47',
          'D01 records')
    rows = records(path)
    check(json.loads(json.dumps(summarize(rows))) == json.loads((prior/'scored/summary.json').read_text()),
          'D01 summary')
    selected, hashes = inputs.inputs(root/'manifest')
    cases = []
    for item in records(REF/'records.jsonl'):
        subset = [r for r in rows if r['key'] == item['key'] and r['v1'] == 'UNKNOWN'
                  and min(r['remaining']) == 0]
        if subset:
            observed = simulate(item, subset, source, root, maps, selected, hashes)
            for x in observed:
                check(len(x['results']) == 8, 'angles')
                x['truth'] = item['labels'][x['candidate']]
                print(json.dumps(x, allow_nan=False), flush=True)
            cases.extend(observed)
    check(len(cases) == 4 and len({(r['key'], r['candidate']) for r in cases}) == 4, 'case count')
    with (dest/'remeasured.json').open('x') as handle:
        print(json.dumps(dict(cases=cases, summary=stats(rows, cases)), indent=2, allow_nan=False), file=handle)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
