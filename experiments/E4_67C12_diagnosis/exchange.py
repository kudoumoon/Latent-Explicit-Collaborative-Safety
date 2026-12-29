"""C12-D. Matched two-way exchange on sealed action scores. Evaluation only."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C9_motion.metrics import _reduce
from experiments.E4_67C11_value.panels import registration, SOURCE
from experiments.E4_67C11_value.foreground_score import offline
from experiments.E4_67C11_value.replay import receipt
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C11_value.bridge_train import variants
from .contrast import (D3, REPORT, B4, EVAL, VOTES, HEADS, TOL, COUNT, check, panels,
                       read, proposals, counts, archive, read_votes, digest, dump, response,
                       equal_bits, diff, signs, rectangular)

C12B = '94cd5ff562beca39593b8174f311b17ee9e9cca8762e4082884ce68d336c1619'
C12C = 'd8fe285fd4cbb98a41280740873327e5d818bd01ba5b1a3f012ea354ea8c5886'
LOC = '39650d89d9be7695ad1372918d0a70da5db2ee1cf6f4d4d8a0e6e7497c7fcf2c'


def split(ii, ij, ji, jj):
    # First index selects a plan, second supplies the observed vote table.
    ai, aj, di, dj = ii-ji, ij-jj, ii-ij, ji-jj
    a, d = (ai+aj)/2, (di+dj)/2
    require(np.allclose(a+d, ii-jj, atol=1e-10, rtol=0) and
            np.allclose(ai-aj, di-dj, atol=1e-10, rtol=0), 'exchange identity')
    return dict(address_i=ai, address_j=aj, depth_i=di, depth_j=dj, address=a,
                depth=d, interaction=ai-aj, total=ii-jj)


def coordinates(scores, rows, donors):
    """Pick the other arm of each pair. For rectangles subtract b within arm."""
    source, dest = rows[:, 0]//34, rows[:, 1]//34
    require((source != dest).all() and (rows[:, 0] % 34 == rows[:, 1] % 34).all(), 'action')
    if rows.shape[1] == 4:
        require((rows[:, :2]//34 == rows[:, 2:]//34).all() and
                (rows[:, 2] % 34 == rows[:, 3] % 34).all(), 'stable action')

    def col(name, offset):
        a = scores[name].ravel()[rows[:, offset]]
        return a if rows.shape[1] == 2 else a-scores[name].ravel()[rows[:, offset+2]]
    j = donors[:, source] == dest
    require((j.sum(0) == 1).all(), 'unique exchange')
    return split(col('own', 0), np.where(j[0], col('d1', 0), col('d2', 0)),
                 np.where(j[0], col('s1', 0), col('s2', 0)), col('own', 1))


def macro(v, ids):
    scene, parent, pair = ids
    p, u, _ = _reduce(pair, v.astype(float)[:, None])
    g, z, _ = _reduce(p//3, u)
    _, sg, _ = _reduce(scene[g], z)
    require(np.array_equal(g, np.unique(parent)) and len(sg) > 1, 'group strata')
    leave = (sg.sum()-sg)/(len(sg)-1)
    return [float(sg.mean()), float(leave.min()), float(leave.max())]


def profile(d, ids):
    return dict(**signs(d), macro_positive=macro(d > TOL, ids),
                macro_difference=macro(d, ids))


def flip(a, b):
    return ((a > TOL) & (b < -TOL)) | ((a < -TOL) & (b > TOL))


def parts(votes, plans, readers, donors, actions, masks):
    """Reconstruct contributions from exact source sets."""
    pins = archive(votes, VOTES)
    pieces, swaps = {}, {}
    for name in HEADS:
        pieces[name] = np.zeros((3, 90, 34, 54))
        for j in (1, 2):
            swaps[name, j] = np.zeros((90, 34, 54))
    for i, a in enumerate(actions):
        data = read_votes(votes, f'{231+i:03d}', pins)
        require(np.array_equal(data['actions'], a), 'action')
        for name in HEADS:
            idx = plans[name][231+i]
            for z, mask in enumerate(masks):
                select = idx[mask[i, idx]]
                if len(select):
                    pieces[name][z, i] = counts(data, select)
            for j in (1, 2):
                peer = plans[name][231+donors[j-1, i]]
                swaps[name, j][i] = counts(data, peer)
    for k, x in pieces.items():
        require(np.array_equal(x.sum(0), readers[k]), 'W partition')
    return pieces, swaps


def match(census, base, views, ix, y, gate):
    entries = receipt(base)
    table = {(r['trial'], r['idx']): r for r in receipt(census)}
    status = np.empty((90, 34), dtype=int)
    truth = np.empty_like(status)
    admitted = np.empty_like(status, dtype=bool)
    for i, (entry, order, v) in enumerate(views):
        trial = entries[entry['index']]['trial']
        rows = [table[trial, k] for k in order]
        status[i] = [dict(REJECT=1, UNKNOWN=0)[r['v3']] for r in rows]
        truth[i] = [dict(BLOCK=1, CONTACT=2, FREE=0)[r['y']] for r in rows]
        admitted[i] = [r['protocol'] != 'counterfactual_static' for r in rows]
        require(np.array_equal(status[i], v['current'] | v['hit'].any(1)), 'V3 witness set')
    require(np.array_equal(truth.ravel()[ix], y) and np.array_equal(admitted.ravel()[ix], gate),
            'C12-C row identity')
    return status.astype(bool)


def history_ids(ix, scene, pairs):
    n = 3*len(scene)
    arms = np.empty(n, int)
    require(np.array_equal(np.sort(ix[:, :, 0].ravel()//34), np.arange(n)), 'arm permutation')
    arms[ix[:, :, 0]//34] = np.arange(n).reshape(-1, 3)
    a, b = arms[pairs[:, :2]//34].T
    require((a//3 == b//3).all() and (a != b).all(), 'matched history pair')
    return scene, a//3, 3*(a//3)+(a % 3+b % 3)-1


def outcomes(effects, ids, same, v3, rows, extra):
    def pair(a, b):
        return int(flip(effects[a], effects[b]).sum())

    for k in ('depth_i', 'depth_j', 'depth', 'interaction'):
        require((np.abs(effects[k][same]) <= 1e-10).all(), 'common-mask identity')
    total = effects['total']
    w = extra['W']
    require(np.allclose(sum(extra.values()), total, rtol=0, atol=1e-10), 'W sum')
    blocked, free = v3.ravel()[rows[:, :2]].T
    states = {}
    for i in (0, 1):
        for j in (0, 1):
            m = (blocked == i) & (free == j)
            states[str(i)+str(j)] = dict(n=int(m.sum()), score=signs(total[m]), W=signs(w[m]))
    overlap = dict(all_equal=int(same.sum()), delta=signs(total[same]),
                   W=signs(w[same]), both_unknown=int((same & ~blocked & ~free).sum()))
    return dict(by_component={k: profile(a, ids) for k, a in {**effects, **extra}.items()},
                address_flip=pair('address_i', 'address_j'), depth_flip=pair('depth_i', 'depth_j'),
                opposed=pair('address', 'depth'), identical_votes=overlap, v3=states,
                W_opposes_rest=int(flip(w, total-w).sum()),
                correct_without_W=int(((total > TOL) & (abs(w) <= TOL)).sum()))


def symmetric(bank, rows, plans, same, effects):
    """Every nonzero difference on this stratum must arise within the address XOR."""
    indices = np.flatnonzero(same)
    counts_xor = []
    for j in indices:
        row = rows[j]
        i, k = row[:2]//34
        xor = np.zeros(COUNT, dtype=bool)
        xor[plans[i]] = True
        xor[plans[k]] ^= True
        bits = np.unpackbits(bank[row], axis=1).astype(np.int8).reshape(len(row), COUNT, 18)
        di = bits[0] if len(row) == 2 else bits[0]-bits[2]
        dj = bits[1] if len(row) == 2 else bits[1]-bits[3]
        require(np.array_equal(di, dj), 'packed vote identity')
        n = int((xor & di.any(1)).sum())
        require(n > 0 or abs(effects['total'][j]) <= TOL, 'address support')
        counts_xor.append(n)
    return dict(equal=len(indices), xor_active=int(np.count_nonzero(counts_xor)))


def main(out, bridge, table, votes, writer, screen, loc, prep, base, source, contrast, census):
    meta = check(bridge, D3)
    b = check(contrast, C12B)
    c = check(census, C12C)
    require(c['parents'][0] == digest(base/'done.json') and b['parents'][:5] == [D3, REPORT, EVAL, VOTES, B4]
            and digest(contrast/'summary.json') == b['summary']
            and digest(contrast/'private.npz') == b['private'], 'C12 seals')
    benchmark = json.loads((contrast/'summary.json').read_bytes())
    designs = meta['designs']
    x = _npz(bridge/'design.npz', meta['design'], designs)
    w = _npz(bridge/'weights.npz', meta['weights'],
             [s+'_'+k for s in ('joint', 'binary') for k in designs])
    raw = _npz(bridge/'scores.npz', meta['scores'], ['G', *meta['names']])
    roster = _npz(bridge/'roster.npz', meta['roster'], ('groups', 'donors', 'scenes', 'actions'))
    r = _npz(table/'evaluation.npz', check(table, EVAL)['private'], ('ix', 'y', 'gate', 'scene'))
    ix, y, gate, scene = [r[k] for k in ('ix', 'y', 'gate', 'scene')]
    rows, rect = panels(ix, y, gate)
    del rows['within']
    with np.load(contrast/'private.npz', allow_pickle=False) as prev:
        require(all(np.array_equal(prev[j], v) for j, v in rows.items()), 'contrast order')
    views, groups, scenes = registration(prep, base, source)
    require(np.array_equal(roster['groups'], groups) and np.array_equal(roster['scenes'], scenes)
            and np.array_equal(roster['actions'], np.stack([v['actions'] for _, _, v in views])),
            'roster')
    v3 = match(census, base, views, ix, y, gate)
    mask, ok, _ = offline(source, views, groups)
    rec = check(loc, LOC)
    require(rec['writer'] == B4 and rec['source'] == SOURCE and rec['votes'] == VOTES
            and digest(loc/'facts.npz') == rec['facts'], 'B4')
    with np.load(loc/'facts.npz', allow_pickle=False) as f:
        require(np.array_equal(f['mask'], mask) and np.array_equal(f['ok'], ok), 'B4 mask')
    plans = proposals(writer, screen)
    donors = roster['donors']
    masks = (mask, ok & ~mask, ~ok)
    require(np.array_equal(sum(m.astype(int) for m in masks), np.ones_like(mask)), 'availability')
    pieces, swaps = parts(votes, plans, x, donors, roster['actions'], masks)
    bank = response(votes, archive(votes, VOTES), roster['actions'], None, x['full'])
    same = {j: equal_bits(bank, m) for j, m in rows.items()}
    private = dict(**rows, v3=v3, **{k+'_same': q for k, q in same.items()})
    summary = {}
    for k in HEADS:
        inputs = dict(own=x[k], **dict(variants(x[k], swaps, donors, k, 0)))
        for branch in ('joint', 'binary'):
            key = branch+'_'+k
            beta = w[key]
            scores = {tag: read(val, beta) for tag, val in inputs.items()}
            for tag, delta in scores.items():
                name = key if tag == 'own' else key+'_'+tag
                require(delta.tobytes() == raw[name].tobytes(), 'exchange '+name)
            pieces_scores = {n: read(z, beta) for n, z in zip(
                ['W', 'valid_other', 'incomplete'], pieces[k], strict=True)}
            require(np.allclose(sum(pieces_scores.values()), raw[key], rtol=0, atol=1e-10),
                    'own contribution')
            primary = rectangular((raw['G']+raw[key]).ravel()[ix], rect, scene)[0]
            require(primary == benchmark[key]['primary'], 'C12-B scoring')
            summary[key] = {}
            for j, panel in rows.items():
                effects = coordinates(scores, panel, donors)
                terms = {n: diff(t.ravel()[panel]) for n, t in pieces_scores.items()}
                require(np.allclose(effects['total'], diff(raw[key].ravel()[panel]),
                                    atol=1e-10, rtol=0), 'orientation')
                ids = history_ids(ix, scene, panel)
                data = outcomes(effects, ids, same[j], v3, panel, terms)
                data['symmetric'] = symmetric(bank, panel, plans[k][231:], same[j], effects)
                data['population'] = dict(n=len(panel), pairs=len(np.unique(ids[2])),
                                          groups=len(np.unique(ids[1])),
                                          scenes=len(np.unique(scene[ids[1]])))
                summary[key][j] = data
                private.update({key+'_'+j+'_'+n: x0 for n, x0 in {**effects, **terms}.items()})
            summary[key]['vs_G'] = benchmark[key]['vs_G']
            print(key, 'six exchanges and three contributions verified', flush=True)
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **private)
    parents = [digest(d/'done.json') for d in (bridge, table, votes, writer, screen, loc, prep,
                                               base, source, contrast, census)]
    dump(out/'done.json', dict(parents=parents, summary=dump(out/'summary.json', summary),
                               private=digest(out/'private.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
