"""C23-I. Pre-intervention address access and dose under a fixed, paired readout."""
from pathlib import Path
import sys

import numpy as np

from . import donor as d
from .donor import s, dump, digest, require, b

H1 = 'b1f678b419d85d9ca594b5446c3f1f60b994dbfd83071428f582be9ae4f5ae02'


def slot(near, h):
    roles = h.copy()
    roles[..., 1] += roles[..., 0]
    all_values = (near[..., None]*roles[..., None, :]).reshape(-1, 2, 12, 12, 16)
    top = all_values.max(3, keepdims=True)
    hit = all_values == top
    unique = hit & (hit.sum(3, keepdims=True) == 1)
    return unique.reshape(-1, 2, 144, 16), top


def choose(proof, hits, wins, near, native):
    candidates = []
    for j in hits:
        if proof[d.donor(j)] or not wins[0, j].any():
            continue
        for k in range(j//12*12, j//12*12+12):
            if proof[k] or proof[d.donor(k)] or len({j, k, d.donor(j), d.donor(k)}) != 4:
                continue
            if not wins[0, k].any() or wins[1, j].any() != wins[1, k].any():
                continue
            dist = sum(np.square(v[:, j]-v[:, k]).mean() for v in (near, native))
            candidates.append((np.count_nonzero(wins[:, j] != wins[:, k]), dist, j, k))
    return min(candidates) if candidates else None


def paired_delta(delta):
    size = np.linalg.norm(delta.reshape(len(delta), 2, -1), axis=-1)
    scale = np.divide(size.min(1, keepdims=True), size, out=np.zeros_like(size), where=size > 0)
    return delta*scale[:, :, None, None], size


def select(raw, z, state, h1):
    rows = h1['rows']
    idx = z['idx__A'].reshape(-1, 4)[rows[:, 0]]
    proof = raw['proof'].reshape(-1, 144)[rows[:, 0]]
    valid = np.take_along_axis(proof, idx, 1)
    require(len(rows) == 251 and valid.any(1).all() and np.array_equal(idx, h1['nominated'])
            and np.array_equal(valid, h1['verified']), 'H population')
    m, p, h, alt = (v[rows//34, rows % 34] for v in state)
    near = p.reshape(-1, 2, 144, 3, 4).max(-2)
    flags, top = slot(near, h)
    choices = []
    for i in range(len(rows)):
        result = choose(proof[i], idx[i, valid[i]], flags[i], near[i], h[i])
        if result is not None:
            choices.append((i, *result))
    packed = np.asarray(choices).reshape(-1, 5)
    require(np.array_equal(rows, raw['row__within'][raw['hit__A'].ravel()[raw['row__within'][:, 0]]]),
            'A selection')
    return dict(rows=rows, choices=packed, flags=flags, slots=top), (m, p, h, alt, near)


def audit(data, h1, raw, z, state, w):
    m, p, h, alt, near = state
    rows = data['rows']
    report, scores = {}, {}
    for col, name in enumerate(('proof', 'control')):
        matched = h1['status'] == 'matched'
        other = d.intervene(h[matched], alt[matched], h1['address'][:, col])
        same = np.all(slot(near[matched], other)[1] == data['slots'][matched], axis=(1, 2, 3, 4))
        scores['prior_'+name] = same
        report['prior_'+name] = int(same.sum())
    require((report['prior_proof'], report['prior_control']) == (3, 92), 'H review')
    chosen = data['choices']
    ix = chosen[:, 0].astype(int)
    ok = np.zeros(len(rows), bool)
    ok[ix] = True
    require(not (ok & (h1['status'] != 'matched')).any(), 'prior eligibility')
    for name, keep in [('all', np.ones(len(ok), bool)), ('one', h1['verified'].sum(1) == 1)]:
        report[name] = {}
        for tag, mask in [('eligible', keep), ('matched', keep & ok), ('excluded', keep & ~ok)]:
            i = rows[mask, 0]
            report[name][tag] = dict(n=len(i), actions=len(np.unique(i)),
                                     scenes=len(np.unique(raw['scene'][i//34])))
    if not len(ix):
        return report, scores
    ids = chosen[:, -2:].astype(int)
    delta = np.stack([(alt[ix]-h[ix])[np.arange(len(ix)), :, col] for col in ids.T], 1)
    limited, size = paired_delta(delta)
    scores['size'] = size
    norms = np.linalg.norm(limited.reshape(len(ix), 2, -1), axis=2)
    require(np.allclose(norms[:, 0], norms[:, 1], rtol=1.e-12, atol=1.e-14), 'dose mismatch')
    report.update(zero=int((size.min(1) == 0).sum()), max_dose_error=float(abs(np.diff(norms)).max()),
                  mean_mismatch=float(chosen[:, 1].mean()), exact_flags=int((chosen[:, 1] == 0).sum()))
    orig = d.read(m[ix], p[ix], h[ix], w)
    for key in orig:
        require(np.array_equal(orig[key], z['risk__'+d.HEADS[key]].ravel()[rows[ix]]), 'original replay')
        scores[key] = orig[key]
    for test, change in [('natural', delta), ('equal', limited)]:
        for j, pos in enumerate(ids.T):
            new = h[ix].copy()
            if test == 'natural':
                new = d.intervene(new, alt[ix], pos)
            else:
                new[np.arange(len(ix)), :, pos] += change[:, j]
            same = np.all(slot(near[ix], new)[1] == data['slots'][ix], axis=(1, 2, 3, 4))
            report[test+'_no_change_'+str(j)] = int(same.sum())
            for key, score in d.read(m[ix], p[ix], new, w).items():
                scores[test+'_'+key+str(j)] = score
        for group, take in [('all', np.ones(len(ix), bool)), ('one', h1['verified'][ix].sum(1) == 1)]:
            if not take.any():
                continue
            panel = {}
            index = rows[ix, 0][take]
            for key, value in orig.items():
                baseline = d.margin(value[take])
                u, v = [d.margin(scores[test+'_'+key+str(j)][take]) for j in range(2)]
                item = d.cluster(index, raw['scene'][index//34], v-u)
                for label, result in [('proof', u), ('control', v)]:
                    item[label] = dict(drop=float(d.equal(index, baseline-result).mean()),
                                       gain=int(((baseline <= d.TOL) & (result > d.TOL)).sum()),
                                       loss=int(((baseline > d.TOL) & (result <= d.TOL)).sum()))
                panel[key] = item
            report[group][test] = panel
    return report, scores


def main(out, old, *args):
    meta = s.check(old, H1)
    require(meta['script'] == digest(d.__file__) and meta['parents'] == d.PARENTS, 'H receipt')
    h1 = s.read(old, 'traces', meta['traces'], ('rows', 'nominated', 'verified', 'address', 'status'))
    raw, z, w, state = d.inputs(*args)
    choice, vectors = select(raw, z, state, h1)
    pin = b.save(out, 'selection', choice)
    report, scores = audit(b._npz(out/'selection.npz', pin, choice.keys()), h1, raw, z, vectors, w)
    dump(out/'done.json', dict(parent=H1, script=digest(__file__), selection=pin,
                               scores=b.save(out, 'scores', scores), summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *map(Path, sys.argv[2:]))
