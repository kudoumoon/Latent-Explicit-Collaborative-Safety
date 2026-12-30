"""L3. Train on one parent at a time for contrasts. Inference never requires a sibling.

python -B -m experiments.E4_68L_evidence.transfer OUT GATE DISPUTE DUAL BATCH
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68K_relations.packet import DISPUTE
from .evalgate import SHAPE, TAGS, PARENT, checked_prob
from .gate import logistic

PINS = ('3f621b3027ef715ecb9fbd892355b10094bb2bd3f9895f4cef19e0a35de9d08b',
        DISPUTE, '697c6815a3e27cc3ce29550408b6a383f9538280bfbc34d12a494206392aada0',
        '6715c38a593ace9425f9a560a18500f18fb34104d1dc2c552c43c6f3b2fca15d')
ARMS = ('conditional', 'unpaired', 'rotated', 'scores', 'reply', 'overall', 'marginal')


def contrasts(y, allowed):
    """Same parent and identical physical command. Ordering is for training or scoring only."""
    check(y.shape == allowed.shape and len(y) % 3 == 0, 'triplets')
    for h in range(0, len(y), 3):
        edges = [(h+i, h+j, d) for i in range(3) for j in range(3) if i != j
                 for d in np.flatnonzero(allowed[h+i] & allowed[h+j] & y[h+i] & ~y[h+j])]
        if edges:
            yield np.array(edges, dtype=int).T


def design(x, rot, arm):
    # Given the immutable fixed marginal, change in union = change in active-only.
    check(np.allclose(x[..., 7], x[..., 8], rtol=0, atol=1.e-12), 'change identity')
    end = {'scores': 3, 'reply': 17}.get(arm, 41)
    raw = (rot if arm == 'rotated' else x)[..., :end]
    return np.delete(raw, 8, -1) if end > 8 else raw


def fit(x, rot, train, fixed, active, arm):
    """Labels are pre-sliced. Scored rows never join the contrast formation."""
    target = fixed | active if arm == 'overall' else active
    mask = np.ones_like(active) if arm in ('overall', 'marginal') else ~fixed
    a = design(x, rot, arm)
    mat = a[train]
    check(target.shape == mat.shape[:2] and np.unique(target[mask]).size == 2, 'eligible states')
    terms = [] if arm == 'unpaired' else [
        mat[i, k]-mat[j, k] for i, j, k in contrasts(target, mask)]
    weights, losses = logistic(mat[mask], target[mask], terms)
    return weights, dict(n=int(mask.sum()), positives=int(target[mask].sum()),
                         groups=len(terms), pairs=sum(map(len, terms)),
                         coef=weights.tolist(), losses=losses)


def infer(x, rot, beta, arm):
    r = expit(design(x, rot, arm) @ beta)
    fixed = x[..., 4]
    return r if arm == 'overall' else fixed+(1.-fixed)*r


def load(gate, dispute, dual, batch):
    meta = []
    for folder, pin in zip((gate, dispute, dual, batch), PINS, strict=True):
        check(digest(folder/'done.json') == pin, 'sealed input')
        meta.append(json.loads((folder/'done.json').read_text()))
    paths = [gate/'teaching.npz', dispute/'snapshot.npz', dual/'rows.jsonl', batch/'paired.jsonl']
    hashes = (meta[0]['matrix'], meta[1]['snapshot'], meta[2]['files']['rows.jsonl']['sha256'],
              meta[3]['files']['paired.jsonl'])
    check(all(digest(x) == y for x, y in zip(paths, hashes)), 'private input')
    rows = [json.loads(s) for s in paths[2].read_text().splitlines()]
    check([(r['h'], r['d']) for r in rows] == list(np.ndindex(SHAPE)), 'action order')
    labels = {}
    for tag in ('fixed', 'active', 'state'):
        z = np.array([r[tag] for r in rows]).reshape(SHAPE)
        check(np.isin(z, ('BLOCK', 'CONTACT', 'FREE')).all(), 'unresolved source state')
        labels[tag] = z == 'BLOCK'
        if tag == 'state':
            labels['contact'] = z == 'CONTACT'
    check(np.array_equal(labels['fixed'] | labels['active'], labels['state']), 'scope labels')
    return paths, labels


def train_and_seal(out, bank, fixed, active):
    pred = {name: np.full((3, *SHAPE), np.nan) for name in ARMS}
    stats = {}
    for fold in range(4):
        tr, te = [np.flatnonzero((np.arange(39)//3 % 4 == fold) == val) for val in (False, True)]
        for i, seed in enumerate(TAGS[:3]):
            key = f'{fold}_{seed}'
            x, rot = bank[key+'_x'], bank[key+'_rot']
            check(np.array_equal(x[..., :17], rot[..., :17]) and np.allclose(
                x[..., 4]+x[..., 5], expit(x[..., 2]), rtol=0, atol=1.e-12), 'fixed marginal')
            for arm in ARMS:
                beta, info = fit(x, rot, tr, fixed[tr], active[tr], arm)
                pred[arm][i, te] = infer(x[te], rot[te], beta, arm)
                stats[key+'_'+arm] = info
    for x in pred.values():
        checked_prob(x, (3, *SHAPE))
    with (out/'trained.npz').open('xb') as stream:
        np.savez(stream, **pred)
    with (out/'training.json').open('x') as stream:
        json.dump(stats, stream, allow_nan=False)
    return len(stats)


def summarize(z, risk, alarm, old, k5, quads, edges):
    y, f, m, c = (z[k] for k in ('state', 'fixed', 'active', 'contact'))
    def counts(mask):
        return dict(n=int(mask.sum()), miss=int((mask & y & ~alarm).sum()),
                    false=int((mask & ~y & ~c & alarm).sum()), contact=int((mask & c & alarm).sum()))

    def score(qs):
        result = []
        for q in qs:
            i, j, a, b = [q[k] for k in ('h', 'k', 'a', 'b')]
            result.append([alarm[i, a] and alarm[j, a], alarm[i, b] and not alarm[j, b]])
        return dict(n=len(qs), a=sum(int(a) for a, _ in result),
                    b=sum(int(b) for _, b in result), joint=sum(int(a and b) for a, b in result))

    i, j, d = edges
    return dict(**counts(np.ones_like(y)), original=counts(np.indices(SHAPE)[1] == 0),
                mothers=[counts(PARENT == g) for g in range(13)],
                by_source={k: counts(v) for k, v in
                           dict(both=f & m, fixed=f & ~m, active=m & ~f).items()},
                vs_i8=dict(corrected=int((~old & alarm & y).sum()), harmful=int((old & ~alarm & y).sum())),
                vs_k5=dict(corrected=int((~k5 & alarm & y).sum()), harmful=int((k5 & ~alarm & y).sum())),
                quads=score(quads), supported=score([q for q in quads if q['supported']]),
                pairs=dict(n=int(len(i)), rank=int((risk[i, d] > risk[j, d]).sum()),
                           both=int((alarm[i, d] & ~alarm[j, d]).sum())))


def main(out, gate, dispute, dual, batch):
    out.mkdir(parents=True, exist_ok=True)
    paths, z = load(gate, dispute, dual, batch)
    with np.load(paths[0]) as bank:
        fitted = train_and_seal(out, bank, z['fixed'], z['active'])
    # Read the paired example labels and frozen alert comparisons only after sealing.
    qs = [json.loads(s) for s in paths[3].read_text().splitlines()]
    qs = [q for q in qs if q['same']]
    edges = np.concatenate(list(contrasts(z['active'], ~z['fixed'])), axis=1)
    results, policy = {}, {}
    with np.load(paths[1]) as old, np.load(out/'trained.npz') as bank:
        risk, ref, scope = old['I8_risk'], old['I8_alarm'], old['scope']
        k5 = old['scores_positive_alarm']
        controls = dict(I8=(risk, ref), K2=(old['partner'], old['partner'] >= .5),
                        K5=(old['scores_positive_risk'], k5))
        for name in ARMS:
            raw = bank[name]
            proposal = np.concatenate((raw, raw.mean(axis=0, keepdims=True)))
            post = np.where(scope, proposal, risk)
            warning = np.where(scope, post >= .5, ref)
            check(not (old['floor'] & ~warning).any(), 'unprotected')
            controls[name] = post, warning
        for name, (post, warning) in controls.items():
            policy[name] = warning
            policy[name+'_score'] = post
            results[name] = {tag: summarize(z, post[i], warning[i], ref[i], k5[i], qs, edges)
                             for i, tag in enumerate(TAGS)}
            a = results[name]['mean']
            print(name, a['miss'], a['false'], a['quads'], a['pairs'])
    with (out/'policy.npz').open('xb') as stream:
        np.savez(stream, **policy)
    files = {k: digest(out/k) for k in ('training.json', 'trained.npz', 'policy.npz')}
    with (out/'done.json').open('x') as stream:
        json.dump(dict(pins=PINS, fits=fitted, results=results, files=files,
                       scope='Exploratory offline alerts. No physical permissions.'), stream,
                  allow_nan=False, indent=2)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
