"""Association evidence checks and finite-sample observation ceilings."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, check_hash, digest, records
from experiments.E4_05_witness.probe import state
from experiments.E4_12_extent.audit import occupied
from . import scene, match

PEN = 'PENETRATION'


def ceiling(rows, lookup, key):
    groups = defaultdict(Counter)
    for r in rows:
        h = lookup[r['seed'], r['world']]
        frames = tuple(h['hashes'])
        if key == 'full':
            token = frames
        elif key == 'bag':
            token = tuple(sorted(frames))
        elif key == 'ends':
            token = (frames[0], frames[-1])
        elif key == 'gray':
            token = tuple(h['gray'])
        else:
            token = frames[key]
        groups[r['seed'], r['cid'], token][r['truth']] += 1
    return dict(correct=sum(max(c.values()) for c in groups.values()), groups=len(groups),
                mixed=sum(len(c) > 1 for c in groups.values()))


def table(rows, lookup):
    bounds = {str(k): ceiling(rows, lookup, k) for k in ('full', 'bag', 'ends', 'gray', *range(24))}
    stats = {}
    for label in (PEN, 'FREE'):
        sel = [r for r in rows if r['truth'] == label]
        check(len(sel) == len(rows)//2, 'balance')
        stats[label] = dict(n=len(sel), v3=Counter(r['v3']['decision'] for r in sel),
                            records=Counter(r['evidence']['status'] for r in sel))
    methods = {}
    for name in (*match.METHODS, 'reference'):
        def pred(r):
            return r[name] if name == 'reference' else r['pred'][name]
        counts = {k: Counter(pred(r) for r in rows if r['truth'] == k) for k in stats}
        correct = sum(counts[k][k] for k in stats)
        if name != 'reference':
            check(correct <= bounds['full']['correct'], 'inconsistent predictions')
        corrected = sum(pred(r) == PEN and r['v3']['decision'] == 'PASS'
                        and r['truth'] == PEN for r in rows)
        methods[name] = dict(correct=correct, counts=counts, old_pass_alarm=corrected)
    return dict(n=len(rows), truth=stats, methods=methods, bounds=bounds)


def score(histories, rows):
    lookup = {(h['meta']['seed'], h['meta']['world']): h for h in histories}
    expected = set(product(scene.SEEDS, scene.WORLDS))
    check(set(lookup) == expected and len(histories) == len(expected), 'history keys')
    paths = scene.paths()
    keys = set(product(scene.SEEDS, scene.WORLDS, paths))
    check({(r['seed'], r['world'], r['cid']) for r in rows} == keys and len(rows) == len(keys), 'rows')
    identities = {}
    for (seed, w), h in lookup.items():
        check(h['meta'] == scene.generate(seed, w), 'geometry')
        check(len(h['hashes']) == len(h['gray']) == 24 and h['gray'][6:19] == [4800]*13, 'occlusion')
        check(digest(''.join(h['hashes']).encode()) == h['prefix'], 'prefix')
        for tick, sha in enumerate(h['hashes']):
            check_hash(sha)
            # Before the occlusion there is no exchange information. After it
            # the near ends are outside the field. Only the final loads matter.
            if tick < 6:
                key = w[0], ('same' if w[3] == '1' else w[1])
            elif tick <= 18:
                key = 'screen'
            else:
                key = tuple(h['meta']['targets'][s]['cargo'] for s in match.SIDES)
            check(identities.setdefault((seed, tick, key), sha) == sha, 'visual leak')
        if w[3] == '1':
            other = lookup[seed, w[:2]+str(1-int(w[2]))+'1']
            check(h['hashes'] == other['hashes'], 'identical loads distinguishable')
        check(h['assigned'] == match.assign(h['data']), 'assignment')
    for r in rows:
        w, cid = r['world'], r['cid']
        h = lookup[r['seed'], w]
        check(r['path'] == paths[cid].tolist() and h['prefix'] == r['prefix'], 'action')
        check(all(r[k] == v for k, v in match.classify(h['data'], h['assigned'], cid).items()),
              'recomputed candidate')
        ref = h['meta']['targets'][cid]
        check(abs(r['true_gap']-(1.30-ref['length']-.20)) < 1e-10 and
              r['truth'] == state(r['true_gap']), 'geometry label')
        check(r['reference'] == r['decisions'][int(w[2])], 'association reference')
        ev = r['evidence']
        solids = h['meta']['solids']
        check(r['center'] == [.15, paths[cid][1, 1], .75] and
              ev['now'] == occupied(solids[-1], r['center']), 'current occupancy')
        if r['source'] is not None:
            check(ev['before'] == occupied(solids[r['source']['tick']], r['center'])
                  and ev['margin'] >= .01, 'source')
    main, blind = [table([r for r in rows if r['world'][3] == bit], lookup) for bit in '01']
    check(blind['bounds']['full']['correct'] == blind['n']//2, 'blind ceiling')
    stop = (any(main['methods'][k]['correct'] == main['n'] for k in match.METHODS)
            or main['methods']['reference']['old_pass_alarm'] == 0)
    return dict(main=main, blind=blind, stop=stop,
                no_feasible=sum(not h['assigned']['feasible']['shape'] for h in histories),
                mean_history_ns={k: float(np.mean([h['costs'][k] for h in histories]))
                                 for k in ('write_ns', 'index_ns', 'assign_ns')},
                mean_action_ns={k: float(np.mean([r[k] for r in rows]))
                                for k in ('v3_ns', 'decision_ns')},
                v3_peak=max(h['costs']['peak'] for h in histories))


def recount(root):
    hist = records(root/'histories.jsonl')
    manifest = {name: h for h, name in
                (line.split() for line in (root/'private.sha256').read_text().splitlines())}
    check(len(hist) == len(manifest) == len({h['archive'] for h in hist}), 'archives')
    check(all(manifest[h['archive']] == h['sha256'] for h in hist), 'manifest')
    report = score(hist, records(root/'actions.jsonl'))
    check(report == json.loads((root/'summary.json').read_text()), 'report')
    print('public recount OK', report['main']['methods']['shape'])


if __name__ == '__main__':
    recount(Path(sys.argv[1]))
