"""Join sealed predictions. Recompute every rank and candidate readout before scoring."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.run import check, read, sha
from experiments.E4_67C3_views.model import SIM, METHODS, inputs, load_x, links
from experiments.E4_67C3_views.run import infer

ACTIONS = ('CG', 'baseH')+SIM


def reduce_rows(rows, by_history):
    """View results weight histories within groups. Action results weight candidates."""
    groups = defaultdict(list)
    for item in rows:
        if item['n']:
            groups[item['group']].append(item)
    table = dict(n=sum(r['n'] for r in rows), groups=len(groups),
                 histories=sum(len(items) for items in groups.values()), methods={})
    if not groups:
        return table
    def means(m):
        for items in groups.values():
            if by_history:
                yield np.mean([r['value'][m]/r['n'] for r in items])
            else:
                yield sum(r['value'][m] for r in items)/sum(r['n'] for r in items)
    reference = np.array(list(means('CH')))
    for m in rows[0]['value']:
        y = np.array(list(means(m)))
        check(np.isfinite(y).all(), 'reduction')
        delta = reference-y
        leave = (delta.sum()-delta)/(len(delta)-1) if len(delta) > 1 else None
        table['methods'][m] = dict(total=sum(r['value'][m] for r in rows),
            macro=float(y.mean()), ch_delta=float(delta.mean()), wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            leave=[float(leave.min()), float(leave.max())] if leave is not None else None)
    return table


def links_report(audit, top, counts, swaps, save, out, i):
    cat = lambda key: np.concatenate([a[key] for a in audit])
    src = cat('index')
    sizes, dest, covered = cat('size'), cat('dest'), cat('covered')
    translated = np.concatenate([np.full(len(a['index']), a['metres'] > .01) for a in audit])
    select = np.hstack([top[r][:, a['index']] for r, a in enumerate(audit)])
    hit = {m: select[j] == dest for j, m in enumerate(METHODS)}
    multi = sizes > 1
    counts.update(dict(all=len(src), zero=int((sizes == 0).sum()), single=int((sizes == 1).sum()),
                       multi=int(multi.sum()), unreachable=int((~covered).sum()),
                       multi_missing=int((multi & ~covered).sum()),
                       multi_abstain=int((multi & (select[METHODS.index('CG')] < 0)).sum()),
                       same_cell=int((src == dest).sum())))
    cos, margin = {}, {}
    for m in SIM:
        cos[m], margin[m] = [np.concatenate([a['align'][m][j] for a in audit]) for j in (0, 1)]
    all_rows = np.ones(len(src), bool)
    for label, mask in [('all', all_rows), ('multi', multi), ('reachable', multi & covered),
                        ('translation', multi & translated), ('change_cell', multi & (src != dest)),
                        ('rotation_miss', multi & ~hit['rotation'])]:
        save(label, mask, hit)
    save('cosine', all_rows, cos)
    save('margin', multi & covered, margin)
    for m in METHODS:
        swaps[m].update(dict(repaired=int((multi & ~hit['rotation'] & hit[m]).sum()),
                             broken=int((multi & hit['rotation'] & ~hit[m]).sum())))
    ok = multi & covered
    with (out/(i+'.npz')).open('xb') as f:
        np.savez(f, source=src, dest=dest, size=sizes, covered=covered, select=select,
                 translated=translated, cosine=np.stack(list(cos.values())),
                 margins=np.stack(list(margin.values()))[:, ok])


def actions_report(pred, truth, counts, swaps, save, f, i, group):
    labels = truth['labels'].tolist()
    labels[1] = 'STOP'
    labels = np.array(labels)
    pts = truth['count']
    support = pts.max(1) > 0
    loc = {m: pred[m+'_loc'] for m in ACTIONS}
    s = {m: pred[m+'_score'] for m in ACTIONS}
    hit = {m: (loc[m] >= 0) & (pts[np.arange(34), loc[m]] > 0) for m in ACTIONS}
    for label in ('BLOCK', 'FREE', 'CONTACT', 'STOP'):
        mask = labels == label
        save(label, mask, hit)
        save(label+'_address', mask, {m: loc[m] >= 0 for m in ACTIONS})
        counts[label] += int(mask.sum())
    block = labels == 'BLOCK'
    save('supported', block & support, hit)
    for m in ACTIONS:
        swaps[m].update(dict(gain=int((block & ~hit['CG'] & hit[m]).sum()),
                             loss=int((block & hit['CG'] & ~hit[m]).sum()),
                             changed=int((block & (loc[m] != loc['CG'])).sum())))
    for a in range(34):
        print(json.dumps(dict(i=i, group=group, a=a, label=str(labels[a]), points=int(pts[a].sum()),
              address={m: int(loc[m][a]) for m in ACTIONS},
              score={m: float(s[m][a]) for m in ACTIONS},
              hits={m: int(pts[a, loc[m][a]]) if loc[m][a] >= 0 else 0 for m in ACTIONS}),
              allow_nan=False), file=f)
    left = np.arange(6, 20)
    right = left+14
    a = np.where(labels[left] == 'BLOCK', left, right)
    b = np.where(a == left, right, left)
    mask = (labels[a] == 'BLOCK') & (labels[b] == 'FREE')
    rank, strict, ties = {}, {}, {}
    for m in ACTIONS:
        win = s[m][a] > s[m][b]
        ties[m] = s[m][a] == s[m][b]
        rank[m] = win + .5*ties[m]
        strict[m] = (win & (loc[m][a] >= 0) & (loc[m][b] >= 0) & (loc[m][a] != loc[m][b])
                     & (truth['unique'][a-6, loc[m][a]] > 0))
    save('mirror_rank', mask, rank)
    save('mirror_ties', mask, ties)
    save('mirror_hit', mask, {m: hit[m][a] for m in ACTIONS})
    save('mirror_strict', mask, strict)


def main(out, feat, geom, fit, train_pairs, pred, dev_pairs):
    fi, gi, pi, train, dev = inputs(feat, geom, fit)
    load = lambda folder: json.loads((folder/'index.json').read_bytes())
    pin, targets, fitted = map(load, (pred, dev_pairs, train_pairs))
    check(all((d/'exit').read_text().strip() == '0' for d in (pred, dev_pairs, train_pairs))
          and set(dev) == set(targets) == set(pin['predictions']) and
          pin['train'] == sha(train_pairs/'index.json'), 'order and scope')
    model = read(pred, 'model.npz', pin['model'])
    size = {i: int((links(train_pairs, i, fitted) >= 0).sum()) for i in train}
    view_rows, action_rows = defaultdict(list), defaultdict(list)
    views, actions = Counter(), Counter()
    vdiff, adiff = defaultdict(Counter), defaultdict(Counter)
    with (out/'private.jsonl').open('x') as f:
        for i in dev:
            group = gi[i]['group']
            def reducer(rows):
                def add(key, mask, data):
                    rows[key].append(dict(i=i, group=group, n=int(mask.sum()),
                        value={m: float(v[mask].sum()) for m, v in data.items()}))
                return add
            x, obs = load_x(i, feat, geom, fi, gi)
            baseline = read(fit, i+'.npz', pi['predictions'][i])
            truth = links(dev_pairs, i, targets)
            ref = read(pred, i+'.npz', pin['predictions'][i])
            rec, audit = infer(x, obs, baseline, model, truth)
            check(set(rec) == set(ref) and all(np.array_equal(rec[k], ref[k]) for k in rec),
                  'prediction mismatch')
            links_report(audit, ref['links'], views, vdiff, reducer(view_rows), out, i)
            actual = read(geom, i+'.eval.npz', gi[i]['evaluation'])
            actions_report(ref, actual, actions, adiff, reducer(action_rows), f, i, group)
            print('verified', i, flush=True)
    a = {k: reduce_rows(v, False) for k, v in action_rows.items()}
    v = {k: reduce_rows(r, True) for k, r in view_rows.items()}
    check(a['BLOCK']['n'] == 139 and a['supported']['n'] == 105 and
          a['mirror_rank']['n'] == 55 and a['BLOCK']['methods']['CG']['total'] == 87
          and a['BLOCK']['methods']['baseH']['total'] == 86 and sum(actions.values()) == 782,
          'C2 denominators')
    summary = dict(train_links=sum(size.values()), train_active=sum(n > 0 for n in size.values()),
                   view_counts=views, action_counts=actions, rotation_diff=vdiff, cg_diff=adiff,
                   views=v, actions=a)
    (out/'group_rows.json').write_text(json.dumps([view_rows, action_rows], allow_nan=False))
    (out/'summary.json').write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
