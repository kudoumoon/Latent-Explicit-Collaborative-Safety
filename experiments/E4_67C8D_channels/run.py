"""C8-D. Freeze C4 parameters. Accumulate scores independently of offline depth returns."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_67C4_safety.run import features, read, sha, check
from experiments.E4_67C6_readout.metrics import evaluate, comparison
from experiments.E4_67C8B_sources.measure import agrees
from experiments.E4_67C8B_sources.run import get_history
from experiments.E4_67C8D_channels.physical import compress
from experiments.E4_67C8D_channels.measure import (coverage, footprint, variants, frozen_scores,
                                                  depth_rows, depth_table, change_alignment, paired)

PIN = 'ffd2ea01cc54fa42ebd2ac85559c3c20a3a087d056fbc79e9b39c71f57019f7a'
USE = np.arange(34) != 1


def score_panel(rows):
    methods = {}
    for name in rows[0]['logits']:
        res, br, mr = evaluate(rows, name)
        loc = defaultdict(list)
        for r in rows:
            loc[r['group']].extend(r['hits'][name])
        loc = {k: v for k, v in loc.items() if v}
        if name == 'original':
            ref = br, mr, loc
        methods[name] = dict(alarms=res['alarm'], brier=comparison(br, ref[0]),
                             mirror=comparison(mr, ref[1]), location=comparison(loc, ref[2]))
    orig = methods['original']
    check(orig['alarms'] == dict(BLOCK=47, FREE=49, CONTACT=0) and orig['location']['total'] == 87
          and orig['mirror']['total'] == 28, 'baseline totals')
    return methods


def dump(file, data):
    with file.open('x') as f:
        json.dump(data, f, allow_nan=False)
        f.write('\n')


def main(out, depth):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '' and sha(depth/'index.json') == PIN
          and (depth/'exit').read_text().strip() == '0', 'physical seal')
    depth_ix = json.loads((depth/'index.json').read_bytes())
    _, keys = archive('C8A', 'quartets', 's67c8ascore1', 'private.json')
    broot, _ = archive('C8B', 'sources', 's67c8bscore1', 'summary.json')
    _, prev = archive('C8C', 'weights', 's67c8cscore1', 'summary.json')
    pins = {n: h for h, n in (line.split(maxsplit=1) for line in
                              (broot/'manifest.sha256').read_text().splitlines())}
    feat = archive('C2', 'local', 's67c2feat1', 'index.json')
    geom = archive('C2', 'local', 's67c2geo3', 'index.json')
    c2, direct = archive('C2', 'local', 's67c2fit1', 'index.json')
    job = archive('C4', 'safety', 's67c4fit1', 'index.json')
    params = read(job[0], 'fitted.npz', job[1]['model'])
    w = {k.split('__')[1]: v for k, v in params.items() if k.startswith('joint__')}
    root, gi = geom
    train, dev = [[i for i, v in gi.items() if v['split'] == s] for s in ('train', 'dev')]
    gs = [{gi[i]['group'] for i in pool} for pool in (train, dev)]
    check(len(train) == 28 and len(dev) == 23 and len(gs[0]) == 14 and len(gs[1]) == 11
          and not gs[0] & gs[1] and set(dev) == set(depth_ix) == set(direct['predictions']), 'split')

    audit = []
    for i in train:
        obs = read(root, i+'.npz', gi[i]['sha'])
        y = read(root, i+'.eval.npz', gi[i]['evaluation'])
        audit.append((gi[i]['group'], coverage(features(obs)[0], y)))
    train_scope = footprint(audit)
    active = np.asarray(train_scope['action']) > 0
    print('audited training query coverage', len(train), flush=True)

    rows, dev_scope, cache = [], [], {}
    # Write readouts for all movements before opening the new depth histograms.
    for i in dev:
        h = get_history(i, feat, geom, job, params, w)
        r, g = [h['x'][k] @ w[k] for k in ('H', 'G')]
        bias = h['cmd'] @ w['cmd']
        d = h['d']
        logits, top = {}, {}
        for name, field in variants(r, active).items():
            l, j, s = frozen_scores(field, g, d, bias)
            if name == 'original':
                agrees(s, h['scores'])
                agrees(l[USE], h['logits'][USE])
                rev, _, reverse_s = frozen_scores(r[:, ::-1], g[:, ::-1], d[:, :, ::-1], bias)
                agrees(reverse_s, s)
                agrees(rev[USE], l[USE])
            logits[name] = [float(x) if use else None for x, use in zip(l, USE)]
            top[name] = j.tolist()
        dump(out/(i+'.json'), dict(logits=logits, top=top))
        y = h['truth']
        block = np.flatnonzero(y['labels'] == 'BLOCK')
        hits = {k: (y['count'][block, np.array(v)[block]] > 0).astype(int).tolist()
                for k, v in top.items()}
        rows.append(dict(i=i, group=gi[i]['group'], labels=y['labels'].tolist(),
                         f1=int(y['f1']), logits=logits, hits=hits,
                         supported=int((y['count'][block] > 0).any(1).sum())))
        dev_scope.append((gi[i]['group'], coverage(d, y)))
        cache[i] = dict(r=r, g=g, d=d, hist=compress(y['hist'])*1024, source=h['scores'])
        print('sealed predictions', len(rows), flush=True)
    check(sum(r['supported'] for r in rows) == 105, 'historical support')
    risk = score_panel(rows)
    dump(out/'private.json', rows)

    depth_results = defaultdict(list)
    for i in dev:
        x = cache[i]
        measure = read(depth, i+'.npz', depth_ix[i])
        x['hits'] = measure['actions']
        witness = measure['witness'].astype(float)
        fields = variants(x['r'], active)
        counts = x['d'].sum(0)
        fields.update(camera=x['g'], combined=x['r']+x['g'], coverage=counts)
        for k, v in read(c2, i+'.npz', direct['predictions'][i]).items():
            if k in ('H', 'G', 'prior'):
                fields['C2_'+k] = compress(v)[:, :8]
        check({'C2_H', 'C2_G', 'C2_prior'} <= fields.keys(), 'references')
        for name, m, use in [('all', x['hist'], np.ones(len(counts), dtype=bool)),
                             ('reachable', x['hist'], counts.sum(1) > 0),
                             ('witness', witness, witness.sum(1) > 0)]:
            depth_results[name].append(depth_rows(m, use, fields, gi[i]['group']))
    dump(out/'depth_groups.json', depth_results)

    pairs = []
    for f in sorted({r['f1'] for r in rows if r['f1'] >= 0}):
        left, right = [r['i'] for r in rows if r['f1'] == f]
        old, new = cache[left], cache[right]
        check(np.array_equal(old['d'], new['d']) and np.array_equal(old['g'], new['g']),
              'matched history conditions')
        pairs.append(change_alignment(old, new, active))
    check(len(pairs) == 4, 'four distinct pairs')
    local = []
    for key, ref in zip(keys, prev['cases'], strict=True):
        check(key['case'] == ref['case'], 'C8-C key')
        (i, a), (_, b), (j, _), _ = key['keys']
        name = ref['case']+'.npz'
        trace = read(broot, name, pins[name])
        agrees(trace['d'], cache[i]['d'][[a, b]])
        local.append(paired(cache[i], cache[j], [a, b], ref, trace['contributions'].argmax(1)))
    report = dict(train=train_scope, dev=footprint(dev_scope),
                  column_norm=np.linalg.norm(w['H'], axis=0).tolist(), risk=risk,
                  depth={k: depth_table(v) for k, v in depth_results.items()},
                  matched=pairs, cases=local)
    dump(out/'summary.json', report)
    print('matched 4 history pairs, 3 quartets, 6 peaks and original C4', flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
