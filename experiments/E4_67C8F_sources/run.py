"""C8-F: separate source nomination, return of physical summaries, and scoring."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_67C2_local.run import read, sha, check, shift
from experiments.E4_67C8B_sources.measure import agrees
from experiments.E4_67C8D_channels.measure import frozen_scores
from experiments.E4_67C8D_channels.run import dump, score_panel
from experiments.E4_67C8E_components.components import USE
from experiments.E4_67C8E_components.run import inputs
from experiments.E4_67C8F_sources import gap, metrics

ACTIVE = [int(i) for i in np.flatnonzero(USE)]
DEPTH = ('uniform', 'prior', 'R', 'V', 'G', 'C', 'H', 'CG')
BUDGETS = dict(one=1, two=2, four=4, recent=2)


def ordered(score, positive=False, start=0):
    """Stable address tie-break on live cells. Only C2 requires positive mass."""
    check(not (np.isnan(score) | np.isposinf(score)).any(), 'scores')
    idx = np.flatnonzero(score[start:] > (0 if positive else -np.inf))+start
    return idx[np.argsort(-score[idx], kind='stable')][:4].tolist()


def shortlist(scores, start, size):
    pools = {name: ordered(s, name.startswith('C2_'), start)[:size] for name, s in scores.items()}
    if size == 2:
        lead = pools['joint'][:1]
        alt = [j for j in pools['C2_CG'] if j not in lead]
        pools['mix'] = lead+alt[:1]
    return pools


def recent_start(n):
    check(n > 0 and n % 390 == 0, 'grid')
    return (n//390//2)*390


def readouts(x, base):
    h, g, d, b = (x[k] for k in ('h', 'cam', 'd', 'bias'))
    width = d.sum(2)
    live = width > 0
    check(np.array_equal(live, base['mask']), 'C4 mask')
    scores = {'cover': np.where(live, width, -np.inf)}
    for key, model in [('geom', 'geometry'), ('vae', 'vae')]:
        scores[key] = base[model+'_source']
        check(np.array_equal(np.isfinite(scores[key]), live), 'fitted baseline mask')
    slot = np.repeat(h.reshape(-1, 390, 8).mean(1), 390, axis=0)
    values = dict(joint=h, no_h=np.zeros_like(h), shift=shift(h), h_only=h, slot=slot,
                  **gap.variants(h))
    logits, top = {}, {}
    diff = h[:, 1]-h[:, 0]
    q1, q2 = [np.divide(d[:, :, j], width, out=np.zeros_like(width, float), where=live)
              for j in (0, 1)]
    expected = dict(anchor=-q2*diff, midpoint=(q1-q2)*diff/2,
                    shift_gap=q2*(shift(diff[:, None])[:, 0]-diff))
    for k, v in values.items():
        l, j, s = frozen_scores(v, np.zeros_like(g) if k == 'h_only' else g, d, b)
        if k == 'joint':
            agrees(l[USE], base['joint'][USE])
            agrees(s, base['joint_source'])
        if k in expected:
            agrees(s[live]-scores['joint'][live], expected[k][live])
        scores[k] = s
        if k == 'joint' or k in expected:
            tag = 'original' if k == 'joint' else k
            logits[tag] = [float(z) if ok else None for ok, z in zip(USE, l)]
            top[tag] = j.tolist()
    return scores, logits, top


def proposals(i, x, feat, joint, direct, reference):
    old = read(joint[0], i+'.npz', joint[1]['predictions'][i])
    direct_scores = read(direct[0], i+'.npz', direct[1]['predictions'][i])
    s, logits, top = readouts(x, old)
    rays = x['rays']
    for method in DEPTH:
        scores = np.einsum('atb,tb->at', rays, direct_scores[method][:, :80])/4
        peaks = scores.max(1)
        actual = np.where(peaks > 0, scores.argmax(1), -1)
        check(np.array_equal(actual, direct_scores[method+'_loc']), 'C2 location '+method)
        agrees(peaks, direct_scores[method+'_score'])
        s['C2_'+method] = scores
    n = len(x['h'])
    recent = recent_start(n)
    pools = {key: {} for key in BUDGETS}
    for a in ACTIVE:
        local = {k: v[a] for k, v in s.items()}
        full = shortlist(local, 0, 4)
        two = {k: ids[:2] for k, ids in full.items()}
        two['mix'] = two['joint'][:1]+[k for k in two['C2_CG'] if k != two['joint'][0]][:1]
        observed = reference['pairs'][str(a)]
        check(two['joint'] == observed['c4'] and two['mix'] == observed['cg'], 'C8-E addresses')
        pools['one'][str(a)] = {k: ids[:1] for k, ids in full.items()}
        pools['two'][str(a)] = two
        pools['four'][str(a)] = full
        pools['recent'][str(a)] = shortlist(local, recent, 2)
    check(top['original'] == reference['top']['original'], 'C8-E first')
    raw = read(feat[0], i+'.npz', feat[1][i]['sha'])
    size = {k: raw[k].nbytes for k in ('H', 'C', 'V')}
    size.update(CG=direct_scores['CG'].nbytes, cells=n, kept=n-recent)
    return dict(pools=pools, logits=logits, top=top, size=size)


def review(ids, rays, hist):
    """Logical address-limited read. Histograms are observed only after nomination."""
    check(len(ids) <= 4 and len(set(ids)) == len(ids), 'unique locations')
    if not ids:
        return dict(pick=-1, tie=False, values=[])
    dist = hist[ids]
    check(np.isfinite(dist).all() and (dist >= 0).all(), 'depth summary')
    agrees(dist.sum(1), np.ones(len(ids)))
    scores = (rays[ids]*dist[:, :80]).sum(1)/4
    valid = np.flatnonzero(dist[:, :81].sum(1) > 0)
    choices = valid[scores[valid] == scores[valid].max()] if len(valid) else valid
    return dict(pick=ids[choices[0]] if len(choices) else -1, tie=len(choices) > 1,
                values=scores.tolist())


def seal_choices(out, keys, geometry, store, receipt):
    physical = {}
    nbytes = []
    for i in keys:
        file = geometry[0]/(i+'.eval.npz')
        check(sha(file) == geometry[1][i]['evaluation'], 'histogram fingerprint')
        with np.load(file, allow_pickle=False) as f:
            hist = f['hist']
        nbytes.append(hist[0].nbytes)
        path = out/(i+'.json')
        check(sha(path) == receipt[i], 'sealed nominations')
        pools = json.loads(path.read_bytes())['pools']
        rays = store[i]['rays']
        physical[i] = {}
        for kind, moves in pools.items():
            physical[i][kind] = {a: {k: review(ids, rays[int(a)], hist) for k, ids in methods.items()}
                                 for a, methods in moves.items()}
    check(len(set(nbytes)) == 1, 'consistent histogram dtype')
    dump(out/'review.json', physical)
    return nbytes[0]


def outcome(ids, decision, points):
    pick = decision['pick']
    check(pick == -1 or pick in ids, 'reviewed address')
    positive = pick >= 0 and decision['values'][ids.index(pick)] > 0
    return dict(ids=ids, pick=pick, first=bool(ids and points[ids[0]]),
                hit=bool(pick >= 0 and points[pick]), any=bool(points[ids].any()),
                tie=decision['tie'], positive=bool(positive))


def common_reference(old, new, actions):
    """Evaluate both histories under the same old gap, using anchor position scores."""
    take = np.asarray(actions)
    gap_old = old['h'][:, 1]-old['h'][:, 0]
    d = old['d'][take]
    width = d.sum(2)
    q2 = np.divide(d[:, :, 1], width, out=np.zeros_like(width, float), where=width > 0)
    control, restored = [], []
    for state in (old, new):
        h = state['h'].copy()
        h[:, 1] = h[:, 0]
        values, _, local = frozen_scores(h, state['cam'], state['d'], state['bias'])
        control.append(values[take])
        # Adding q2*g_old to both sides changes the pooling weights at each address.
        scores = local[take]+q2*gap_old
        restored.append(state['bias'][take]+np.logaddexp.reduce(scores, axis=1)
                        -np.log((width > 0).sum(1)))
    return control[1]-control[0], restored[1]-restored[0]


def matched(store, records, truth):
    def panel(x, y, actions):
        source, target = index[x], index[y]
        a = actions[0]
        check(source['labels'][a] == 'FREE' and target['labels'][a] == 'BLOCK', 'change')
        if len(actions) == 2:
            b = actions[1]
            check(source['labels'][b] == target['labels'][b] == 'FREE', 'free side')
        response = gap.exchange(store[x], store[y], actions, truth[y][a])
        deltas = {m: [values[j]-source['logits'][m][j] for j in actions]
                  for m, values in target['logits'].items()}
        agrees(response['delta'], deltas['original'])
        anchor, restored = common_reference(store[x], store[y], actions)
        agrees(anchor, deltas['anchor'])
        agrees(np.subtract(response['delta'], response['all']['drop']), restored)
        response['old_gap_both'] = restored.tolist()
        response['ablations'] = deltas
        return response
    index = {r['i']: r for r in records}
    pairs, cases = [], {}
    for k in sorted({r['f1'] for r in records if r['f1'] >= 0}):
        source, target = sorted([r for r in records if r['f1'] == k],
                                key=lambda r: r['labels'][0], reverse=True)
        pairs.append(panel(source['i'], target['i'], [0]))
    _, keys = archive('C8A', 'quartets', 's67c8ascore1', 'private.json')
    for key in keys:
        (i, a), (ii, b), (j, aa), (jj, bb) = key['keys']
        check((i, j, a, b) == (ii, jj, aa, bb), 'roles')
        cases[key['case']] = panel(i, j, [a, b])
    check(len(pairs) == 4 and len(cases) == 3, 'history panels')
    return dict(command=pairs, quartets=cases)


def evaluate(out, keys, geom, store, receipt, hist_bytes):
    root, gi = geom
    choices = json.loads((out/'review.json').read_bytes())
    panels = {k: [] for k in BUDGETS}
    totals, truth, records = {}, {}, []
    for i in keys:
        path = out/(i+'.json')
        check(sha(path) == receipt[i], 'fixed nominations')
        p = json.loads(path.read_bytes())
        for name, size in p['size'].items():
            totals[name] = totals.get(name, 0)+size
        y = read(root, i+'.eval.npz', gi[i]['evaluation'])
        truth[i] = y['count'] > 0
        group = gi[i]['group']
        block = np.flatnonzero(y['labels'] == 'BLOCK')
        hits = {m: truth[i][block, np.asarray(top)[block]].astype(int).tolist()
                for m, top in p['top'].items()}
        records.append(dict(i=i, labels=y['labels'].tolist(), f1=int(y['f1']), group=group,
                            hits=hits, logits=p['logits']))
        for a in ACTIVE:
            supported = truth[i][a]
            start = recent_start(len(supported))
            row = dict(i=i, a=a, g=group, label=str(y['labels'][a]),
                       alarm=p['logits']['original'][a] >= 0, supported=bool(supported.any()),
                       remaining=bool(supported[start:].any()))
            for kind in panels:
                nominations = p['pools'][kind][str(a)]
                reviewed = choices[i][kind][str(a)]
                methods = {k: outcome(v, reviewed[k], supported) for k, v in nominations.items()}
                panels[kind].append(dict(**row, methods=methods))
    totals['bytes_per_summary'] = hist_bytes
    totals['supported_recent'] = sum(r['remaining'] for r in panels['recent'] if r['label'] == 'BLOCK')
    rows = panels['two']
    check(len(rows) == 759 and sum(r['supported'] for r in rows) == 105 and
          sum(r['label'] == 'BLOCK' and not r['alarm'] for r in rows) == 92, 'denominators')
    dump(out/'outcomes.json', panels)
    dump(out/'risk.json', records)
    risk = score_panel(records)
    stats = {k: metrics.panel(rows, BUDGETS[k]) for k, rows in panels.items()}
    for method, expected in [('joint', (87, 92, 94)), ('mix', (87, 93, 95))]:
        z = stats['two'][method]['block']
        check((z['first'], z['hit'], z['any']) == expected and
              stats['two'][method]['silent']['hit'] == 51, 'C8-E replay')
    print('verified original support, scores and both C8-E envelopes', flush=True)
    for k, n in [('geom', 68), ('C2_H', 86), ('C2_G', 64), ('C2_C', 83), ('C2_CG', 87)]:
        check(stats['one'][k]['block']['first'] == n, 'original reference '+k)
    changes = matched(store, records, truth)
    dump(out/'summary.json', dict(storage=totals, results=stats, risks=risk, matched=changes))
    print('finished source budgets and paired restores', flush=True)


def main(out):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    joint = archive('C4', 'safety', 's67c4fit1', 'index.json')
    feat = archive('C2', 'local', 's67c2feat1', 'index.json')
    geom = archive('C2', 'local', 's67c2geo3', 'index.json')
    direct = archive('C2', 'local', 's67c2fit1', 'index.json')
    keys = [i for i, rec in geom[1].items() if rec['split'] == 'dev']
    check(len(keys) == 23 and len({geom[1][i]['group'] for i in keys}) == 11, 'dev')
    params = read(joint[0], 'fitted.npz', joint[1]['model'])
    w = {k.split('__')[1]: v for k, v in params.items() if k.startswith('joint__')}
    root, index = archive('C8E', 'components', 's67c8escore2', 'predictions.json')
    check(set(index) == set(keys), 'C8-E sealed inputs')
    store, receipts = {}, {}
    for i in keys:
        old = root/(i+'.json')
        check(sha(old) == index[i], 'C8-E prediction hash')
        state = inputs(i, feat, geom, params, w)
        store[i] = state
        data = proposals(i, state, feat, joint, direct, json.loads(old.read_bytes()))
        path = out/(i+'.json')
        dump(path, data)
        receipts[i] = sha(path)
        print('sealed nominations', len(receipts), flush=True)
    dump(out/'predictions.json', receipts)
    size = seal_choices(out, keys, geom, store, receipts)
    dump(out/'reviews.sha.json', {'review.json': sha(out/'review.json')})
    print('sealed physical choices for all methods', flush=True)
    evaluate(out, keys, geom, store, receipts, size)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
