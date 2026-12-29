"""C8-G. Train on previous episodes, seal all writes, then reveal candidate queries."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_67C2_local.geometry import addresses, check, ray
from experiments.E4_67C2_local.run import sha, read
from experiments.E4_67C4_safety.head import weights
from experiments.E4_67C8D_channels.run import dump
from experiments.E4_67C8F_sources.run import review, ACTIVE
from experiments.E4_67C8G_memory import memory as mem
from experiments.E4_67C8G_memory.metrics import summarize
from experiments.E4_67C8G_memory.v3 import strict


def pinned(folder, pin, name):
    manifest = folder/'manifest.sha256'
    check(sha(manifest) == pin and (folder/'exit').read_text().strip() == '0', 'input run')
    files = {k: v for v, k in (l.split(maxsplit=1) for l in manifest.read_text().splitlines())}
    check(sha(folder/name) == files[name], name)
    return json.loads((folder/name).read_bytes())


def load_array(folder, i, index, source):
    p = folder/(i+'.npy')
    check(source == index[i]['source'] and sha(p) == index[i]['sha'], 'source fingerprint')
    return np.load(p, mmap_mode='r', allow_pickle=False)


def commits(i, refs):
    (g, gi), (f, fi), (d, di), norm = refs
    entry = gi[i]
    file = g/(i+'.npz')
    check(sha(file) == entry['sha'], 'old poses')
    with np.load(file, allow_pickle=False) as obs:
        k, poses = obs['K'], obs['poses']
    h = load_array(f, i, fi, entry['source'])
    depth = load_array(d, i, di, entry['source'])
    check(len(poses) in (3, 7) and len(h) == len(depth) == len(poses)*390, 'duration')
    check([p['n'] for p in fi[i]['parts']] == ([13, 29] if len(poses) == 7 else [13]), 'prefix')
    local = mem.anchor(poses[0])
    for lo, hi in [(0, 3), (3, 7)]:
        if lo < len(poses):
            use = slice(lo*390, hi*390)
            response = ((h[use]-norm['H_mu'])/norm['H_scale']) @ norm['joint__H']
            check(np.isfinite(response).all(), 'H')
            yield mem.batch(k, local @ poses[lo:hi], depth[use], response, lo*390)


def train(keys, refs):
    g, gi = refs[0]
    x, h, y, groups = [], [], [], []
    for i in keys:
        batches = list(commits(i, refs))
        x.append(np.concatenate([u for _, u in batches]))
        h.append(np.concatenate([r['h'] for r, _ in batches]))
        check(gi[i]['split'] == 'train', 'labels')
        with np.load(g/(i+'.eval.npz'), allow_pickle=False) as f:
            check(sha(g/(i+'.eval.npz')) == gi[i]['evaluation'], 'train scores')
            y.append(mem.credits(f['count']))
        groups.append(gi[i]['group'])
    w = weights(groups, list(map(len, y)))
    x, h, y = map(np.concatenate, (x, h, y))
    return dict(geo=mem.fit(x, y, w), joint=mem.fit(np.column_stack((x, h)), y, w))


def retain(out, i, refs, models):
    limits = {m+str(b): (m, b) for m in mem.METHODS for b in mem.BUDGETS}
    active = {k: np.empty(0, dtype=mem.RECORD) for k in limits}
    trace, diagnostic = [], []
    for records, x in commits(i, refs):
        scores = mem.utility(x, records['h'], models)
        for key, (name, cap) in limits.items():
            active[key] = mem.select(active[key], records, name, cap, scores)
        trace.append({k: v['id'].tolist() for k, v in active.items()})
        diagnostic.append(records)
    active['full'] = np.concatenate(diagnostic)
    receipts = {}
    for key, data in active.items():
        path = out/(i+'_'+key+'.npy')
        with path.open('xb') as f:
            np.save(f, data, allow_pickle=False)
        receipts[key] = sha(path)
    return dict(receipts=receipts, trace=trace)


def point_count(record, k, move, pose):
    y, x = np.indices((32, 32)).reshape(2, -1)
    tile = int(record['id']) % 390
    depth = record['depth'].ravel()
    xyz = (ray(k, x+32*(tile % 26), y+32*(tile//26))*depth[:, None]) @ pose[:3, :3].T
    xyz += pose[:3, 3]
    return int((strict(xyz, move) & (depth > 0)).sum())


def shortlist(scores, total, bias):
    live = np.flatnonzero(np.isfinite(scores))
    check(not (np.isnan(scores) | np.isposinf(scores)).any() and len(live) <= total, 'scores')
    if not len(live):
        return [], None, None
    order = live[np.argsort(-scores[live], kind='stable')[:2]]
    base = bias+np.logaddexp.reduce(scores[live])
    return order.tolist(), float(base-np.log(len(live))), float(base-np.log(total))


def query(out, i, pins, g, gi, norm):
    query = read(g, i+'.npz', gi[i]['sha'])
    k, poses, moves = (query[tag] for tag in ('K', 'poses', 'moves'))
    rays, cam = addresses(k, poses, moves)
    d = rays.reshape(34, -1, 8, 10).sum(3)
    widths = d.sum(2)
    base = ((cam-norm['G_mu'])/norm['G_scale']) @ norm['joint__G']
    bias = np.column_stack((moves, np.linalg.norm(moves, axis=1), np.ones(34))) @ norm['joint__cmd']
    candidates = {}
    for key, pin in pins.items():
        file = out/(i+'_'+key+'.npy')
        check(sha(file) == pin, 'memory')
        obj = np.load(file, allow_pickle=False)
        ids = obj['id']
        check(np.all(np.diff(ids) > 0) and obj.dtype == mem.RECORD, 'record order')
        current = np.linalg.inv(mem.anchor(poses[0])) @ obj['pose']
        check(np.allclose(current, poses[ids//390], atol=1e-10, rtol=0), 'retained poses')
        width = widths[:, ids]
        logits = np.full(width.shape, -np.inf)
        live = width > 0
        effect = np.einsum('ajk,jk->aj', d[:, ids], obj['h']+base[ids])
        logits[live] = effect[live]/width[live]+np.log(width[live]/320)
        results = {}
        for a in ACTIVE:
            chosen, value, fixed = shortlist(logits[a], int((widths[a] > 0).sum()), bias[a])
            # Only the two nominated summaries, followed by one exact depth tile.
            result = review(list(range(len(chosen))), rays[a, ids[chosen]], obj['hist'][chosen])
            pick = result['pick']
            loc, count = None, 0
            if pick >= 0:
                cell = chosen[pick]
                loc = int(ids[cell])
                count = point_count(obj[cell], k, moves[a], current[cell])
            results[str(a)] = dict(top=ids[chosen].tolist(), pick=loc, count=count, logit=value,
                                   fixed=fixed, values=result['values'], domain=int(live[a].sum()))
        candidates[key] = results
    return candidates


def evaluate(out, dev, g, gi, preds, writes):
    prev, _ = archive('C8F', 'sources', 's67c8fscore2', 'summary.json')
    old = pinned(prev, 'abecf9fcbdab60b172bef172441cd3e5d633bf3f562005e5b0487e67c6d70322',
                 'outcomes.json')['two']
    audit = {(r['i'], r['a']): r for r in old}
    rows = {b: [] for b in mem.BUDGETS}
    for i in dev:
        y = read(g, i+'.eval.npz', gi[i]['evaluation'])
        obs = read(g, i+'.npz', gi[i]['sha'])
        rays, _ = addresses(obs['K'], obs['poses'], obs['moves'])
        visible = rays.sum(2) > 0
        for a in ACTIVE:
            evidence = y['count'][a] > 0
            label = str(y['labels'][a])
            ref = audit[i, a]
            check(ref['label'] == label and ref['supported'] == bool(evidence.any()), 'C8-F key')
            for b in mem.BUDGETS:
                row = dict(i=i, a=a, label=label, g=gi[i]['group'], n=int(evidence.sum()),
                           early=int(evidence[:1170].sum()), slots=len(evidence)//390,
                           old_alarm=ref['alarm'], methods={})
                for name in (*mem.METHODS, 'full'):
                    key = 'full' if name == 'full' else name+str(b)
                    ids = np.arange(len(evidence)) if name == 'full' else np.asarray(
                        writes[i]['trace'][-1][key])
                    p = preds[i][key][str(a)]
                    pick, top = p['pick'], p['top']
                    check(p['count'] == (0 if pick is None else y['count'][a, pick]), 'pixel count')
                    check(set(top) <= set(ids) and p['domain'] == visible[a, ids].sum(), 'reach')
                    row['methods'][name] = dict(
                        kept=int(evidence[ids].sum()), live=int((evidence & visible[a])[ids].sum()),
                        pool=int(evidence[top].sum()), hit=p['count'] > 0,
                        first=bool(top and evidence[top[0]]), logit=p['logit'],
                        fixed=p['fixed'], reads=len(top))
                rows[b].append(row)
    dump(out/'outcomes.json', rows)
    summary = {b: summarize(cases) for b, cases in rows.items()}
    dump(out/'summary.json', dict(budgets=summary, bytes_per_record=mem.RECORD.itemsize,
                                  k_bytes=72, historical_slots=[3, 7]))


def main(out, prefix, depth, hp, hd):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    geom = archive('C2', 'local', 's67c2geo3', 'index.json')
    g, gi = geom
    feat = prefix, pinned(prefix, hp, 'index.json')
    tiles = depth, pinned(depth, hd, 'index.json')
    check(gi.keys() == feat[1].keys() == tiles[1].keys(), 'panel')
    train_keys, dev = [[i for i in sorted(gi) if gi[i]['split'] == s] for s in ('train', 'dev')]
    ga, gb = [{gi[i]['group'] for i in keys} for keys in (train_keys, dev)]
    check((len(train_keys), len(dev), len(ga), len(gb)) == (28, 23, 14, 11)
          and ga.isdisjoint(gb), 'split')
    root, info = archive('C4', 'safety', 's67c4fit1', 'index.json')
    params = read(root, 'fitted.npz', info['model'])
    refs = geom, feat, tiles, params
    models = train(train_keys, refs)
    dump(out/'model.json', {k: v.tolist() for k, v in models.items()})
    print('train sealed', sha(out/'model.json'), flush=True)
    writes = {}
    for i in dev:
        writes[i] = retain(out, i, refs, models)
        print('retained', i, flush=True)
    dump(out/'writes.json', writes)
    print('writes sealed', sha(out/'writes.json'), flush=True)
    preds = {i: query(out, i, writes[i]['receipts'], g, gi, params) for i in dev}
    dump(out/'queries.json', preds)
    choices = {i: {m: {a: v['pick'] for a, v in preds[i][m+'390' if m != 'full' else m].items()}
                   for m in (*mem.METHODS, 'full')} for i in dev}
    dump(out/'choices.json', choices)
    print('queries sealed', sha(out/'queries.json'), sha(out/'choices.json'), flush=True)
    evaluate(out, dev, g, gi, preds, writes)
    print('G1-G4 scored', flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:])
