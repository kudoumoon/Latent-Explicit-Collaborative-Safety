"""C7-F6. Two reads on frozen histories. Discount repeated samples only for ranking.

This is a deterministic test of the available feedback, not a trained relation
model. The first block's depth histogram is not pixel-aligned. It must never
be used for revoking evidence, certifying free space or executing a candidate.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.geometry import bank_check, ray, sweep
from experiments.E4_67C3_views.model import GEOM, FIT
from experiments.E4_67C7B_residual.predict import check, close, index, read, save, sha
from experiments.E4_67C7D_support.score import aggregate

BASE = '40a8aca311fae61fa419a8a6bb7843f68a0e7f6791ba81683917b2dacccb1d4a'
DEV = '28d79ea839adbe862a385f8d916cc01d7f0c91fdaa8b6efb5321f8991884d3e3'
ACTIVE = np.flatnonzero(np.arange(34) != 1)
METHODS = ('cg_return', 'cg', 'cg_overlap', 'cg_probes', 'cg_reverse',
           'geo_return', 'geo', 'geo_overlap', 'geo_probes', 'geo_reverse', 'c4')


def write(out, name, value):
    with (out/name).open('x') as f:
        json.dump(value, f, allow_nan=False)


def inputs(geom, base):
    gi, bi = index(geom, GEOM), index(base, BASE)
    dev = {i for i in gi if gi[i]['split'] == 'dev'}
    check(bi['geom'] == GEOM and set(bi['files']) == dev and len(dev) == 23, 'panel')
    return gi, bi


def first_cells(p):
    check(np.array_equal(np.unique(p['a']), ACTIVE), 'command bank')
    result = []
    for a in ACTIVE:
        where = p['a'] == a
        cells = p['j'][where]
        check(np.all(np.diff(cells) > 0), 'address order')
        result.append(cells[p['c4'][where].argmax()])
    return np.array(result)


def query(out, geom, dev, base):
    """Trusted replay. Only the first tile of each candidate leaves this process."""
    gi, bi = inputs(geom, base)
    di = index(dev, DEV)
    check(di['prediction'] == BASE and di['files'].keys() == bi['files'].keys(), 'depth pin')
    files = {}
    for i, h in bi['files'].items():
        first = first_cells(read(base, i+'.npz', h))
        raw, probes = geom/(i+'.eval.npz'), dev/(i+'.npz')
        check(sha(raw) == gi[i]['evaluation'] and sha(probes) == di['files'][i], 'depth')
        with np.load(raw, allow_pickle=False) as obs, np.load(probes, allow_pickle=False) as counts:
            hist = obs['hist'][first]
            measured = counts['counts'][:, ACTIVE, first].T
        check(measured.shape == (33, 4) and hist.shape == (33, 82), 'first query dimensions')
        files[i] = save(out/(i+'.npz'), dict(first=first, hist=hist, probes=measured))
    write(out, 'index.json', dict(files=files, geometry=GEOM, base=BASE, dev=DEV))
    print('first queries', len(files)*33, flush=True)


def projected_depth(points, inverse, k, first):
    xyz = points @ inverse[:3, :3].T+inverse[:3, 3]
    valid = np.flatnonzero(xyz[:, 2] > 1e-7)
    pix = xyz[valid, :2]/xyz[valid, 2:]*k.diagonal()[:2]+k[:2, 2]
    cell = np.floor((pix+.5)/32)
    overlap = (cell[:, 0] == first % 26) & (cell[:, 1] == (first % 390)//26)
    chosen = valid[overlap]
    return chosen, xyz[chosen, 2]


def discounts(depth, hist, probes):
    """Order is measured, all overlap, only probes, reversed valid depth bins."""
    check(hist.shape == (82,) and np.all(hist >= 0) and
          np.isclose(hist.sum(), 1.) and np.all(depth > 0), 'histogram')
    total, clear, blocked, invalid = map(int, probes)
    check(min(probes) >= 0 and clear+blocked+invalid <= total, 'probe counts')
    # Empty sample set supplies no observed empty space.
    fraction = clear/total if total else 0.
    lower = np.arange(81)*.05
    cutoff = np.searchsorted(lower, depth+np.maximum(.02, .01*depth), side='right')
    mass = np.vstack((hist[:81], hist[80::-1]))
    tail = np.column_stack((mass[:, ::-1].cumsum(1)[:, ::-1], np.zeros(2)))
    measured, reverse = fraction*tail[:, cutoff]
    return np.vstack((measured, np.ones(len(depth)), np.full(len(depth), fraction), reverse))


def samples(obs):
    k, moves, poses = (obs[key] for key in ('K', 'moves', 'poses'))
    bank_check(moves)
    y, x = np.indices((15, 26)).reshape(2, -1)
    r = ray(k, 32*x[:, None]+[7.5, 23.5, 7.5, 23.5], 32*y[:, None]+[7.5, 7.5, 23.5, 23.5])
    z = (np.arange(80)+.5)*.05
    parts = defaultdict(list)
    for slot, pose in enumerate(poses):
        points = ((r @ pose[:3, :3].T)[:, :, None, :]*z[:, None]+pose[:3, 3]).reshape(-1, 3)
        for a, ids in enumerate(sweep(points, moves)):
            if a != 1:
                parts[a].append((points[ids], slot*390+ids//320, ids % 80))
    for a in ACTIVE:
        xyz, loc, band = (np.concatenate(col) for col in zip(*parts.pop(a), strict=True))
        yield a, xyz, loc, band


def choose(values, cells, first, positive=True):
    check(np.isfinite(values).all() and np.count_nonzero(cells == first) == 1, 'scores')
    ids = np.flatnonzero(cells != first)
    if not len(ids):
        return -1
    best = ids[values[ids].argmax()]
    return int(cells[best]) if not positive or values[best] > 0 else -1


def rerank(xyz, loc, band, inverse, k, first, hist, probes, cg, prior, cells, n):
    use = loc != first
    chosen, z = projected_depth(xyz[use], inverse, k, first)
    codes = (loc[use]*80+band[use])[chosen]
    cut = discounts(z, hist, probes)
    counts = np.bincount(loc*80+band, minlength=n*80).reshape(n, 80)[cells]
    check(np.array_equal(np.flatnonzero(np.bincount(loc, minlength=n)), cells), 'coverage')
    base = np.einsum('ij,ij->i', counts, cg[cells, :80])/4
    close(base, prior['cg'])
    close(counts.sum(1), prior['cover'])
    values = dict(cg=prior['cg'], geo=prior['cover'], c4=prior['c4'])
    for name, weights in zip(('return', 'overlap', 'probes', 'reverse'), cut, strict=True):
        removed = np.bincount(codes, weights=weights, minlength=n*80).reshape(n, 80)[cells]
        remaining = counts-removed
        check((remaining >= 0).all(), 'overlap')
        values['cg_'+name] = np.einsum('ij,ij->i', remaining, cg[cells, :80])/4
        values['geo_'+name] = remaining.sum(1)
    picks = [choose(values[m], cells, first, m != 'c4') for m in METHODS]
    return dict(first=int(first), second=picks, nearby=len(chosen),
                affected=len(np.unique(codes//80)), total=int(use.sum()),
                removed=cut.sum(1).tolist(), probes=probes.tolist(),
                score_change={m: float(np.abs(values['cg_return']-values[m]).max())
                              for m in ('cg', 'cg_overlap', 'cg_probes', 'cg_reverse')})


def predict(out, geom, fit, base, query_dir, pin):
    gi, bi = inputs(geom, base)
    fi, qi = index(fit, FIT), index(query_dir, str(pin))
    check(qi['files'].keys() == fi['predictions'].keys() == bi['files'].keys()
          and (qi['geometry'], qi['base'], qi['dev']) == (GEOM, BASE, DEV), 'panel')
    files = {}
    for i, h in bi['files'].items():
        obs = read(geom, i+'.npz', gi[i]['sha'])
        check(set(obs) == {'K', 'poses', 'moves', 'R'}, 'no development labels')
        p = read(base, i+'.npz', h)
        q = read(query_dir, i+'.npz', qi['files'][i])
        check(set(q) == {'first', 'hist', 'probes'} and
              np.array_equal(first_cells(p), q['first']), 'one fixed query per action')
        cg = read(fit, i+'.npz', fi['predictions'][i])['CG']
        inv = np.linalg.inv(obs['poses'])
        n = len(inv)*390
        check(cg.shape == (n, 82) and (cg >= 0).all(), 'CG dimensions')
        rows = []
        for l, (a, xyz, loc, band) in enumerate(samples(obs)):
            first = int(q['first'][l])
            check(a == ACTIVE[l], 'row')
            mask = p['a'] == a
            prior = {k: p[k][mask] for k in ('cg', 'c4', 'cover')}
            r = rerank(xyz, loc, band, inv[first//390], obs['K'], first, q['hist'][l],
                       q['probes'][l], cg, prior, p['j'][mask], n)
            rows.append(dict(a=int(a), **r))
        write(out, i+'.json', rows)
        files[i] = sha(out/(i+'.json'))
        print('sealed', i, flush=True)
    write(out, 'index.json', dict(files=files, methods=METHODS, query=str(pin),
                                  base=BASE, fit=FIT, geometry=GEOM))


def diagnostics(rows):
    return dict(n=len(rows), any_overlap=sum(r['nearby'] > 0 for r in rows),
                discounted=sum(r['removed'][0] > 0 for r in rows),
                empty_probes=sum(r['probes'][0] == 0 for r in rows),
                no_clear=sum(r['probes'][1] == 0 for r in rows),
                score_different={m: sum(r['score_change'][m] > 1e-11 for r in rows)
                                 for m in ('cg', 'cg_overlap', 'cg_probes', 'cg_reverse')})


def score(out, geom, base, pred, pin):
    gi, bi = inputs(geom, base)
    ix = index(pred, str(pin))
    check(ix['files'].keys() == bi['files'].keys() and ix['methods'] == list(METHODS)
          and (ix['base'], ix['fit'], ix['geometry']) == (BASE, FIT, GEOM), 'sealed')
    metrics, records = defaultdict(list), []
    for i, digest in ix['files'].items():
        g = gi[i]['group']
        path = pred/(i+'.json')
        check(sha(path) == digest, 'sealed choices')
        p = read(base, i+'.npz', bi['files'][i])
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        rows = json.loads(path.read_bytes())
        for a, first, row in zip(ACTIVE.tolist(), first_cells(p).tolist(), rows, strict=True):
            check((row['a'], row['first']) == (a, first), 'first')
            mask = p['a'] == a
            cells = p['j'][mask]
            second = np.array(row['second'])
            check(second.shape == (len(METHODS),) and (second != first).all() and
                  np.isin(second[second != -1], cells).all(), 'budget')
            for name, method in [('cg', 'cg'), ('geo', 'cover'), ('c4', 'c4')]:
                replay = choose(p[method][mask], cells, first, method == 'cg')
                check(replay == second[METHODS.index(name)], 'static choice '+name)
            label = str(y['labels'][a])
            support = y['count'][a] > 0
            witness, found = bool(support.any()), bool(support[first])
            check(witness == bool(support[cells].any()) and (not witness or label == 'BLOCK'),
                  'physical support')
            hits = np.zeros(len(METHODS), dtype=int)
            live = second >= 0
            hits[live] = support[second[live]]
            two = np.maximum(int(found), hits)
            records.append(dict(**row, g=g, i=i, label=label, witness=witness, first_hit=found,
                                hits=hits.tolist(), two=two.tolist()))

            def add(key, values):
                metrics[key].append((g, i, a, np.asarray(values, float)))

            if label == 'BLOCK':
                add('two', two)
                add('supported' if witness else 'missing', two)
            if not found:
                add('changed_miss', second != second[0])
                add('no_choice', ~live)
                if witness:
                    add('second_chance', hits)
                    add('changed_chance', second != second[0])
    required = dict(two=139, supported=105, missing=34, changed_miss=672, no_choice=672,
                    second_chance=18, changed_chance=18)
    check(len(records) == 759 and {k: len(v) for k, v in metrics.items()} == required, 'panel')
    stats = {k: aggregate(v, METHODS, False) for k, v in metrics.items()}
    for m, n in [('cg', 95), ('c4', 94), ('geo', 88)]:
        check(stats['two'][m]['total'] == n, 'C7-E replay '+m)
    for m in METHODS:
        check(stats['two'][m]['total'] == 87+stats['second_chance'][m]['total'], 'decomposition')
    misses = [r for r in records if not r['first_hit']]
    chance = [r for r in misses if r['witness']]
    table = {k: [[g, i, a, v.tolist()] for g, i, a, v in vs] for k, vs in metrics.items()}
    write(out, 'private.json', dict(records=records, methods={k: METHODS for k in metrics}, rows=table))
    write(out, 'summary.json', dict(pin=str(pin), query=ix['query'], base=BASE, depth=DEV,
                                    private=sha(out/'private.json'), stats=stats,
                                    labels=Counter(r['label'] for r in records),
                                    first_hits=len(records)-len(misses),
                                    miss=diagnostics(misses), opportunity=diagnostics(chance)))
    print('verified', len(records), len(misses), len(chance), flush=True)


if __name__ == '__main__':
    out, stage, *args = sys.argv[1:]
    {'query': query, 'predict': predict, 'score': score}[stage](Path(out), *map(Path, args))
