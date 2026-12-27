"""C12-F. Decompose address contrast using only ranks. Audit frozen geometric supports."""
import json
import math
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import distances, Body, EPS
from experiments.E4_67C11_value import v3_adapter as v3
from experiments.E4_67C11_value.foreground_score import read_blind
from experiments.E4_67C11_value.intake import load, dump, digest
from experiments.E4_67C11_value.panels import registration, A1
from experiments.E4_67C11_value.replay import receipt
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C11_value.source_check import support as strict_support
from .contrast import (D3, B4, VOTES, EVAL, HEADS, COUNT, TOL, check, panels, signs,
                       response, archive)
from .exchange import history_ids, macro, split, flip
from experiments.E4_67C11_value.loc_metrics import _select
from .competition import tallies, C12D

C12E = '406939a1bda5b41c147271dceadef03c2fea54394832b01d24d2e533c5c9131e'


def order(logits):
    shape = (len(logits), 12, COUNT//12)
    return np.argsort(-logits.reshape(shape), axis=2, kind='stable') + (
        np.arange(12)[None, :, None]*(COUNT//12))


def mixtures(rank, support):
    # First index supplies the rank. The other supplies the observed active count.
    k = support[rank[..., :12]].sum(2)
    p = np.empty((4, 12, 12), dtype=int)
    for side, source in enumerate(rank):
        p[side*3] = source[:, :12]
        for t, r in enumerate(source):
            active = support[r]
            n = k[1-side, t]
            partner = rank[1-side, t, :12]
            p[side+1, t] = partner
            p[side+1, t, support[partner]] = r[active][:n]
    require(np.array_equal(support[p].sum(-1), k[[0, 1, 0, 1]]), 'active budget')
    return p, k


def contrasts(bank, rank, rows, beta, reference, old_seats, old_counts, original_plans):
    trace, active = [], []
    for j, row in enumerate(rows):
        x = np.unpackbits(bank[row], axis=1).reshape(-1, COUNT, 18).astype(np.int8)
        vote = x[:2] if len(row) == 2 else x[:2]-x[2:]
        p, k = mixtures(rank[row[:2]//34], vote.any((0, 2)))
        require(np.array_equal(k, old_seats[j, [0, 3]]), 'original active allocation')
        z = tallies(vote, p)
        require(np.array_equal(p[[0, 3]].reshape(2, 144), original_plans[row[:2]//34])
                and np.array_equal(z[:, [0, 3]], old_counts[j][:, [0, 3]]), 'E allocations')
        s = np.array([[math.fsum(r) for r in arm] for arm in z*beta])
        require(np.allclose(s[:, 0]-s[:, -1], reference[j], rtol=0, atol=1e-10), 'D reference')
        trace.append(s)
        active.append(k)
    return np.stack(trace), np.stack(active)


def partition(s):
    effects = split(*s.T)
    a, b = effects['address'], effects['depth']
    first = (abs(effects['address_i']) > TOL) | (abs(effects['address_j']) > TOL)
    second = (abs(effects['depth_i']) > TOL) | (abs(effects['depth_j']) > TOL)
    return dict(rank=a, count=b, net=effects['total'], interaction=effects['interaction'],
                rank_flip=flip(effects['address_i'], effects['address_j']),
                count_flip=flip(effects['depth_i'], effects['depth_j']),
                rank_only=first & ~second, count_only=second & ~first, both=first & second,
                neither=~first & ~second, opposed=flip(a, b))


def report(scores, k, original, subset, ids):
    result = dict(n=int(subset.sum()), changed=int(((k[:, 0] != k[:, 1]).any(1) & subset).sum()))
    for i, label in enumerate(('i', 'j', 'mean')):
        s = scores[:, i] if i < 2 else scores.mean(1)
        prev = original[:, i] if i < 2 else original.mean(1)
        require(np.allclose(s[:, [0, 3]], prev[:, [0, 3]], rtol=0, atol=1e-10), 'E endpoints')
        terms = partition(s)
        require((terms['rank_only'] | terms['neither'] | (k[:, 0] != k[:, 1]).any(1)).all(),
                'constant seats')
        out = {}
        for key, a in terms.items():
            out[key] = int(a[subset].sum()) if a.dtype == bool else signs(a[subset])
        out['paths'] = {k: signs(v[subset]) for k, v in split(*s.T).items()
                        if k in ('address_i', 'address_j', 'depth_i', 'depth_j')}
        out['outer_vs_count_flip'] = int((flip(partition(prev)['count'], terms['count']) & subset).sum())
        if subset.all():
            out['macro'] = {key: macro(a if a.dtype == bool else a > TOL, ids)
                            for key, a in terms.items()}
        result[label] = out
    return result


def current_hits(base, geo, views):
    records, index = receipt(base), receipt(geo)
    bank = {}
    for h, (entry, permutation, sample) in enumerate(views):
        i = entry['index']
        row = records[i]
        meta = index[i]
        require(digest(geo/meta['name']) == meta['sha'] and meta['input_sha'] == row['sha'], 'A1')
        saved = json.loads((geo/meta['name']).read_bytes())
        x = load(base, row)
        poses, paths = v3.horizontal(x, row['calibration']['up'])
        k, sub = v3.reduced(x['K_rgb'], x['depth_m'])
        state = v3._write(poses, x['t_s'], k, sub, 0, {})
        require(state.digest() == saved['v3_log']['state'] and state.tick == 48, 'V3 digest')
        paths[:, :, 2] = 1.
        hit, _ = strict_support(state, paths, saved['v3'])
        old = state.surface['t'] < 48
        used = old & hit.any(0)
        hit = hit[permutation]
        require(np.array_equal(hit[:, used], sample['hit'])
                and np.array_equal(state.surface['pixel'][used], sample['pixel'])
                and np.array_equal(state.surface['t'][used], sample['tick'])
                and np.array_equal(hit[:, ~old].any(1), sample['current']), 'E0 identity')
        stop = np.flatnonzero(~sample['actions'].any(1))
        require(len(stop) == 1, 'STOP')
        origin = np.repeat(paths[0, :1], 2, axis=0)
        require(np.array_equal(paths[:, 0], np.broadcast_to(origin[0], paths[:, 0].shape)),
                'origin')
        gaps = distances(state.surface['p'], origin, Body.half)-Body.radius
        start = gaps < -EPS
        require(np.array_equal(start, hit[stop[0]]) and (hit | ~start).all(), 'origin subset')
        for j, active in enumerate(hit):
            def ids(mask):
                out = set()
                for p in state.surface['pixel'][mask]:
                    r, c = divmod(int(p), 80)
                    out.add((48, int(p), float(sub[-1, r, c])))
                return out
            bank[34*h+j] = ids(active & ~old & start), ids(active & ~old & ~start)
        if (h+1) % 10 == 0:
            print('V3', h+1, flush=True)
    return bank


def current_table(bank, rows, both, previous):
    outcomes = []
    for i, j in rows:
        a, b = bank[i]
        c, d = bank[j]
        require(not (a & d or b & c), 'common origin classification')
        outcomes.append([len(a), len(b), len(c), len(d), len(a & c), len(b & d),
                         len((a | b)-(c | d)), len((c | d)-(a | b))])
    table = np.array(outcomes)
    flags = table[:, :4].reshape(-1, 2, 2).any(-1)
    require(np.array_equal(previous[:, 2:4], flags), 'E current margins')
    summary = {}
    for tag, select in [('all', np.ones(len(rows), bool)), ('double', both)]:
        x = flags[select]
        t = table[select]
        summary[tag] = dict(n=len(x), present=[[int(((x[:, 0] == i) & (x[:, 1] == j)).sum())
                                                 for j in range(2)] for i in range(2)],
                            start_i=int((t[:, 0] > 0).sum()), start_j=int((t[:, 2] > 0).sum()),
                            common_start=int((t[:, 4] > 0).sum()), later=int((t[:, 5] > 0).sum()),
                            both_types=int((t[:, 4:6] > 0).all(1).sum()),
                            only_i=int((t[:, 6] > 0).sum()), only_j=int((t[:, 7] > 0).sum()),
                            identical_nonempty=int((x.all(1) & ~t[:, 6:].any(1)).sum()))
    return table, summary


def main(out, bridge, table, votes, writer, screen, prep, base, source, exchange, competition, geo):
    check(geo, A1)
    archive_data = []
    for folder, pin in ((exchange, C12D), (competition, C12E)):
        meta = check(folder, pin)
        require(digest(folder/'private.npz') == meta['private'], 'parent data')
        with np.load(folder/'private.npz', allow_pickle=False) as f:
            archive_data.append(dict(f))
    d, e = archive_data
    meta = check(bridge, D3)
    designs = meta['designs']
    x = _npz(bridge/'design.npz', meta['design'], designs)
    w = _npz(bridge/'weights.npz', meta['weights'],
             [s+'_'+k for s in ('joint', 'binary') for k in designs])
    r = _npz(table/'evaluation.npz', check(table, EVAL)['private'], ('ix', 'y', 'gate', 'scene'))
    rows, _ = panels(r['ix'], r['y'], r['gate'])
    del rows['within']
    views = registration(prep, base, source)[0]
    current = current_hits(base, geo, views)
    log, summary = current_table(current, rows['across'], e['both'], e['sources'])
    data = dict(entries=log)
    results = dict(geometry=summary)
    scores = read_blind(writer, B4, screen)
    bank = response(votes, archive(votes, VOTES), np.stack([v['actions'] for _, _, v in views]),
                    None, x['full'])
    for name, panel in rows.items():
        require(np.array_equal(panel, d[name]), 'D order')
        ids = history_ids(r['ix'], r['scene'], panel)
        for k in HEADS:
            key = 'joint_'+k+'_'+name
            ref = np.stack([d[key+'_address_'+a] for a in ('i', 'j')], -1)
            s, count = contrasts(bank, order(scores[k]), panel, w['joint_'+k], ref,
                                 e[key+'_slots'], e[key+'_counts'], _select(scores[k])[1])
            same = d[name+'_same']
            active = same & (abs(d[key+'_total']) > TOL)
            results[key] = {label: report(s, count, e[key+'_scores'], subset, ids)
                            for label, subset in [('all', np.ones_like(same)),
                                                  ('equal', same), ('active', active)]}
            data[key+'_scores'], data[key+'_count'] = s, count
            print(key, flush=True)
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **data)
    parents = [digest(p/'done.json') for p in (bridge, table, votes, writer, screen, prep,
                                               base, source, exchange, competition, geo)]
    dump(out/'done.json', dict(parents=parents, summary=dump(out/'summary.json', results),
                               private=digest(out/'private.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
