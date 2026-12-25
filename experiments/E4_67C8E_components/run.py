"""C8-E. Seal predictions, then address-limited histogram choices, then evaluate."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_67C2_local.geometry import addresses
from experiments.E4_67C4_safety.run import standard, raw, sha, check, read
from experiments.E4_67C4A_audit.run import MIRRORS
from experiments.E4_67C8B_sources.measure import agrees
from experiments.E4_67C8D_channels.measure import frozen_scores
from experiments.E4_67C8D_channels.run import dump, score_panel
from experiments.E4_67C8E_components.components import (USE, fields, strata, compare, grouped,
                                                        matched_table)
from experiments.E4_67C8E_components.compat import inspect_pair, assess

REPLAY = dict(original='original', zero='zero', shift='spatial', flip='active_reverse')


def nominations(s, r, cg):
    """Original first and top distinct alternate. Do not invent a missing CG score."""
    check(np.isfinite(s).sum() >= 2, 'C4 two eligible')
    first = int(s.argmax())
    other = np.array(s, dtype=np.float64, copy=True)
    other[first] = -np.inf
    score = np.einsum('ij,ij->i', r, cg[:, :80])/4
    score[first] = -np.inf
    second = int(score.argmax())
    return {'c4': [first, int(other.argmax())],
            'cg': [first, second] if score[second] > 0 else [first]}


def inputs(i, feat, geom, params, w):
    f, fi = feat
    g, gi = geom
    check(gi[i]['split'] == 'dev' and gi[i]['source'] == fi[i]['source'], 'identity')
    data = raw(i, f, g, fi, gi)
    obs = read(g, i+'.npz', gi[i]['sha'])
    rays, _ = addresses(obs['K'], obs['poses'], obs['moves'])
    d = data['d']
    check(np.array_equal(d, rays.reshape(*d.shape, 10).sum(3)) and not d[:, :, 3:].any(),
          'active columns')
    x = standard(data, params)
    h, cam = [x[k] @ w[k] for k in ('H', 'G')]
    bias = data['cmd'] @ w['cmd']
    return dict(h=h, cam=cam, rays=rays, d=d, bias=bias)


def predict_one(i, feat, geom, direct, joint, params, w):
    state = inputs(i, feat, geom, params, w)
    h, cam, rays, d, bias = [state[k] for k in ('h', 'cam', 'rays', 'd', 'bias')]
    cg = read(direct[0], i+'.npz', direct[1]['predictions'][i])['CG']
    old = read(joint[0], i+'.npz', joint[1]['predictions'][i])
    logits, top, pairs = {}, {}, {}
    for name, v in fields(h).items():
        l, j, s = frozen_scores(v, cam, d, bias)
        if name == 'original':
            agrees(l[USE], old['joint'][USE])
            agrees(s, old['joint_source'])
            check(np.array_equal(np.isfinite(s), old['mask']), 'live')
            pairs = {str(a): nominations(s[a], rays[a], cg) for a in np.flatnonzero(USE)}
        logits[name] = [float(x) if u else None for x, u in zip(l, USE)]
        top[name] = j.tolist()
    pred = dict(logits=logits, top=top, pairs=pairs)
    return pred, state


def seal_histograms(out, store, geometry, keys):
    root, gi = geometry
    result = {}
    for i in keys:
        path = root/(i+'.eval.npz')
        check(sha(path) == gi[i]['evaluation'], 'physical fingerprint')
        with np.load(path, allow_pickle=False) as f:
            hist = f['hist']
        pred = json.loads((out/(i+'.json')).read_bytes())
        rays = store[i]['rays']
        result[i] = {a: {k: inspect_pair(rays[int(a), ids], hist[ids])
                         for k, ids in picks.items()} for a, picks in pred['pairs'].items()}
    dump(out/'reviews.json', result)
    print('sealed both shortlists and all review choices', flush=True)


def evaluation(out, store, geometry, keys, prior):
    root, gi = geometry
    choices = json.loads((out/'reviews.json').read_bytes())
    reviewed, checks, records, coverage, mirror = [], [], [], [], []
    truth = {}
    for i in keys:
        pred = json.loads((out/(i+'.json')).read_bytes())
        y = read(root, i+'.eval.npz', gi[i]['evaluation'])
        g = gi[i]['group']
        block = np.flatnonzero(y['labels'] == 'BLOCK')
        scores, top = pred['logits'], pred['top']
        for k, z in REPLAY.items():
            agrees(np.array(scores[k], float)[USE], np.array(prior[i]['logits'][z], float)[USE])
            check(top[k] == prior[i]['top'][z], 'C8D peak')
        support = y['count'] > 0
        truth[i] = support
        hits = {k: support[block, np.array(t)[block]].astype(int).tolist() for k, t in top.items()}
        records.append(dict(i=i, group=g, labels=y['labels'].tolist(), f1=int(y['f1']),
                            logits=scores, top=top, hits=hits, supported=support[block].any(1).tolist()))
        d = store[i]['d']
        for a in np.flatnonzero(USE):
            live = d[a].sum(1) > 0
            third = d[a, :, 2] > 0
            mask = support[a] & live
            label = str(y['labels'][a])
            coverage.append(dict(i=i, a=int(a), label=label, g=g, live=int(live.sum()),
                                 third=int(third.sum()), hit=int(mask.sum()),
                                 hit3=int((mask & third).sum())))
            address = pred['pairs'][str(a)]
            results = {k: assess(choices[i][str(a)][k], support[a, ids])
                       for k, ids in address.items()}
            reviewed.append(dict(i=i, a=int(a), g=g, label=label, supported=bool(support[a].any()),
                                 alarm=int(scores['original'][a] >= 0), result=results))
            if label == 'BLOCK' and support[a].any():
                matched = compare(store[i]['h'], store[i]['cam'], d[a], support[a])
                checks.append(dict(i=i, a=int(a), g=g, result=matched))
        for a, b in MIRRORS:
            if {y['labels'][a], y['labels'][b]} == {'BLOCK', 'FREE'}:
                if y['labels'][a] == 'FREE':
                    a, b = b, a
                mirror.append(dict(i=i, a=a, b=b, g=g, strata=strata(d[a], d[b], support[a])))
    check(len(checks) == 105 and len(mirror) == 55 and len(reviewed) == 759, 'panel')
    dump(out/'private.json', records)
    dump(out/'candidates.json', dict(reviews=reviewed, matched=checks, coverage=coverage, mirror=mirror))
    return records, truth, reviewed, checks, coverage, mirror


def paired_histories(records, truth, store):
    pairs = []
    for key in sorted({r['f1'] for r in records if r['f1'] >= 0}):
        lo, hi = sorted((r for r in records if r['f1'] == key), key=lambda r: r['labels'][0],
                        reverse=True)
        i, j = lo['i'], hi['i']
        x, y = store[i], store[j]
        check(lo['labels'][0] == 'FREE' and hi['labels'][0] == 'BLOCK' and
              all(np.array_equal(x[k], y[k]) for k in ('cam', 'd', 'bias')), 'F1 pair')
        diffs = {k: v[0]-lo['logits'][k][0] for k, v in hi['logits'].items()}
        pairs.append(dict(delta=diffs, old_points=int(truth[i][0].sum()),
                          contrast=compare(y['h'], y['cam'], y['d'][0], truth[j][0], x['h'])))
    check(len(pairs) == 4, 'F1 count')
    return pairs


def cases(records, store):
    _, keys = archive('C8A', 'quartets', 's67c8ascore1', 'private.json')
    _, ref = archive('C8D', 'channels', 's67c8dscore1', 'summary.json')
    idx = {r['i']: r for r in records}
    data = []
    for key, case in zip(keys, ref['cases'], strict=True):
        (i, a), (ii, b), (j, aa), (jj, bb) = key['keys']
        check((i, a, j, b) == (ii, aa, jj, bb) and case['case'] == key['case'], 'roles')
        check(all(np.array_equal(store[i][k], store[j][k]) for k in ('cam', 'bias', 'd')),
              'registered cases')
        lo, hi = idx[i]['logits'], idx[j]['logits']
        delta = {k: [hi[k][u]-lo[k][u] for u in (a, b)] for k in hi}
        agrees(delta['original'], case['change']['original'])
        peaks = []
        z = []
        for item in (i, j):
            x = store[item]
            z.append(frozen_scores(x['h'], x['cam'], x['d'], x['bias'])[2][[a, b]])
        common_scale = max(np.max(v) for v in z)
        loc = np.argmax(np.exp(z[1]-common_scale)-np.exp(z[0]-common_scale), axis=1)
        for t, peak in zip(loc, case['peaks'], strict=True):
            counts = store[i]['d'][[a, b], t]
            q = counts/counts.sum(1, keepdims=True)
            agrees(q, peak['q'])
            dr = store[j]['h'][t]-store[i]['h'][t]
            agrees(dr, peak['delta'])
            dq = q[1]-q[0]
            parts = [dq[k]*(dr[k]-dr[0]) for k in [1, 2]]
            agrees(sum(parts), peak['local'][1]-peak['local'][0])
            peaks.append(dict(q3=q[:, 2].tolist(), gap_parts=parts))
        data.append(dict(case=key['case'], changes=delta, peaks=peaks))
    return data


def review_table(rows, key):
    result = {}
    for label in ('BLOCK', 'FREE', 'CONTACT', 'supported', 'missing', 'silent_block'):
        def select(r):
            if label in ('supported', 'missing'):
                return r['label'] == 'BLOCK' and r['supported'] == (label == 'supported')
            if label == 'silent_block':
                return r['label'] == 'BLOCK' and not r['alarm']
            return r['label'] == label
        chosen = [(r['g'], r['result'][key]) for r in rows if select(r)]
        data = [r for g, r in chosen]
        counts = {k: sum(r[k] for r in data)
                  for k in ('any_hit', 'only_first', 'only_second', 'has_second')}
        counts['two_only_first'] = sum(r['only_first']*r['has_second'] for r in data)
        summary = {}
        for name, fields in data[0]['scores'].items():
            t = {k: sum(r['scores'][name][k] for r in data) for k in fields}
            values = [(g, r['scores'][name]['hit']-r['scores']['first']['hit']) for g, r in chosen]
            summary[name] = dict(**t, paired=grouped(values))
        result[label] = dict(n=len(data), **counts, methods=summary)
    return result


def exits(records, risk, location):
    rows = []
    for r in records:
        for j, a in enumerate(i for i, y in enumerate(r['labels']) if y == 'BLOCK'):
            hits = r['hits']
            baseline = hits['original'][j]
            now = hits[location][j]
            alarm = int(r['logits'][risk][a] >= 0)
            old = int(r['logits']['original'][a] >= 0)
            rows.append(dict(supported=r['supported'][j], g=r['group'], both=alarm*now,
                             only_alarm=alarm*(1-now), only_hit=now*(1-alarm),
                             neither=(1-alarm)*(1-now), gained=now*(1-baseline),
                             lost=baseline*(1-now), changed=int(r['top'][location][a] != r['top']['original'][a]),
                             rescued=(1-old)*(1-baseline)*max(now, alarm),
                             broken=(1-alarm)*(1-now)*max(old, baseline)))
    result = {}
    for key, flag in [('all', None), ('supported', True), ('missing', False)]:
        sample = [r for r in rows if flag is None or r['supported'] == flag]
        result[key] = dict(n=len(sample), **{k: sum(r[k] for r in sample) for k in sample[0]
                                           if k not in ('g', 'supported')})
    return result


def read_predictions(root, pins, keys):
    records = {}
    for i in keys:
        name = i+'.json'
        check(sha(root/name) == pins[name], 'episode hash')
        records[i] = json.loads((root/name).read_bytes())
        check({'top', 'logits'} <= records[i].keys(), 'C8-D per-episode schema')
    return records


def restore(folder, out, keys):
    """Recover only the completed address selections from the first archived attempt."""
    receipt = folder/'manifest.sha256'
    check(sha(receipt) == 'f3bc1d1544d0ae6f7d2b78176fb994aae8f7919b1d2954103d087a38ddaf9871',
          'recovery source')
    pins = {name: h for h, name in (line.split(maxsplit=1) for line in receipt.read_text().splitlines())}
    check(all(sha(folder/k) == h for k, h in pins.items()), 'failed-run integrity')
    predictions = json.loads((folder/'predictions.json').read_bytes())
    reviews = json.loads((folder/'reviews.json').read_bytes())
    check(set(predictions) == set(keys) == set(reviews) and
          all(set(row) == set(map(str, np.flatnonzero(USE))) for row in reviews.values()),
          'sealed scopes')
    for i, pin in predictions.items():
        check(pin == pins[i+'.json'], 'sealed prediction')
    for name in [i+'.json' for i in keys]+['predictions.json', 'reviews.json']:
        with (out/name).open('xb') as f:
            f.write((folder/name).read_bytes())
        check(sha(out/name) == pins[name], 'copy')
    dump(out/'parent.json', dict(run=folder.name, manifest=sha(receipt)))
    print('restored 23 sealed predictions and 759 choices, scoring only', flush=True)


def main(out, parent=None):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    joint = archive('C4', 'safety', 's67c4fit1', 'index.json')
    feat = archive('C2', 'local', 's67c2feat1', 'index.json')
    geometry = archive('C2', 'local', 's67c2geo3', 'index.json')
    direct = archive('C2', 'local', 's67c2fit1', 'index.json')
    keys = [i for i, rec in geometry[1].items() if rec['split'] == 'dev']
    check(len(keys) == 23 and len({geometry[1][i]['group'] for i in keys}) == 11, 'dev')
    params = read(joint[0], 'fitted.npz', joint[1]['model'])
    weights = {k.split('__')[1]: v for k, v in params.items() if k.startswith('joint__')}
    if parent is None:
        store = {}
        for i in keys:
            pred, store[i] = predict_one(i, feat, geometry, direct, joint, params, weights)
            dump(out/(i+'.json'), pred)
            print('sealed history', len(store), flush=True)
        dump(out/'predictions.json', {i: sha(out/(i+'.json')) for i in keys})
        seal_histograms(out, store, geometry, keys)
    else:
        restore(parent, out, keys)
        store = {i: inputs(i, feat, geometry, params, weights) for i in keys}
    root, _ = archive('C8D', 'channels', 's67c8dscore1', 'summary.json')
    pins = {name: h for h, name in (x.split(maxsplit=1) for x in
                                   (root/'manifest.sha256').read_text().splitlines())}
    check(sha(root/'private.json') == pins['private.json'], 'replay pin')
    prior = read_predictions(root, pins, keys)
    check(set(prior) == set(keys), 'replay episodes')
    records, truth, reviewed, checks, coverage, mirror = evaluation(out, store, geometry, keys, prior)
    risk = score_panel(records)
    print('C4 and C8-D reproduced', flush=True)
    reviews = {k: review_table(reviewed, k) for k in ('c4', 'cg')}
    for k, n in [('c4', 94), ('cg', 95)]:
        check(reviews[k]['BLOCK']['any_hit'] == n and
              reviews[k]['BLOCK']['methods']['first']['hit'] == 87, 'C7-F reference')
    strata_totals = {}
    for kind in ('none', 'same', 'different'):
        arr = np.asarray([x['strata'][kind] for x in mirror])
        strata_totals[kind] = dict(addresses=arr.sum(0).tolist(), pairs=(arr > 0).sum(0).tolist())
    support = {y: {k: sum(r[k] for r in coverage if r['label'] == y)
                   for k in ('live', 'third', 'hit', 'hit3')} for y in ('BLOCK', 'FREE', 'CONTACT')}
    pairs = [('original', 'original'), ('original', 'm'), ('cs', 'm'), ('cs', 'cs'), ('m', 'm')]
    split = {k+'_'+h: exits(records, k, h) for k, h in pairs}
    changes = {k: exits(records, 'original', k)['all'] for k in risk}
    report = dict(risk=risk, split=split, transitions=changes, coverage=support,
                  mirror=strata_totals, physical=reviews, f1=paired_histories(records, truth, store),
                  cases=cases(records, store), matched=matched_table([(r['g'], r['result']) for r in checks]))
    dump(out/'summary.json', report)
    print('verified C7-F envelopes, 4 pairs and 6 peaks. Finished.', flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
