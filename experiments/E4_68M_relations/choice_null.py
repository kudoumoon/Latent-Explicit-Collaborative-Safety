"""M22b. OUT MODEL SCORE FIT DENSITY. Post hoc falsification on the 41 editable decisions."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import choice as ch
from .curve_fit import pinned


PIN = '69518137b8379ffdf5e0f352b0f1f8381faef50903253880d7766e3c31b41285'
SCORE = '5e1d099daa3e8c2284edbb3d68f412ab8fa10eecfc06e18712acd5396c020363'
RANDOM = 6822
REPS = 4096
REFS = ('hy', 'geometry', 'shifted', 'rotate')


def options(history, hy, geo, reps=REPS):
    rng = np.random.default_rng(RANDOM)
    uniform = rng.integers(0, 16, (reps, len(hy)), dtype=np.int16)
    perm = np.empty_like(uniform)
    for h in np.unique(history):
        local = history == h
        perm[:, local] = rng.permuted(np.broadcast_to(hy[local], (reps, local.sum())), axis=1)
    return dict(h36_g24=(4*(hy//4)+geo%4)[None], g36_h24=(4*(geo//4)+hy%4)[None],
                constant=np.broadcast_to(np.arange(16)[:, None], (16, len(hy))),
                uniform=uniform, permute=perm)


def simulate(z, fit, density, h, a):
    records = z['records']
    groups, first, assignment = np.unique(records[:, [0, 2]], axis=0, return_index=True,
                                            return_inverse=True)
    assignment = assignment.reshape(-1)
    ref = {k: z['index_'+k][first] for k in REFS}
    for name, values in ref.items():
        check(np.array_equal(values[assignment], z['index_'+name]), 'shared across candidates')
    choices = {k: x[None] for k, x in ref.items()}
    choices.update(options(groups[:, 0], ref['hy'], ref['geometry']))
    check(not z['retained'].any(), 'no other interval at these edited sites')
    meta = json.loads((density/'done.json').read_bytes())
    hit = fit['hy_6801_hit'][h, a]
    rows = [np.flatnonzero((records[:, 0] == x) & (records[:, 1] == y))
            for x, y in zip(h, a, strict=True)]
    selected = np.zeros_like(hit)
    for mask, idx in zip(selected, rows, strict=True):
        mask[records[idx, 2]] = True
    check((selected <= hit).all() and selected.any(1).all()
          and not fit['hy__hit'][h, a].any(), 'affected sources')
    fixed = fit['fixed_prob'][h, a]
    params = []
    for seed in ch.SEEDS:
        tag = f'hy_{seed}'
        w, b = ch.sh.read_law(density, meta, tag, fit['fold'])
        prior = fit[f'source_{seed}'][h]
        params.append((prior, ((hit & ~selected)*prior).max(-1), (hit*prior).max(-1),
                       fit[tag+'_prob'][h, a], w[h], b[h]))

    def evaluate(codes, accepted):
        outcome = np.empty((len(codes), len(h)), bool)
        for j, ix in enumerate(rows):
            valid = accepted[ix[None], codes[:, assignment[ix]]]
            alarm = []
            for prior, base, full, raw, w, b in params:
                peak = np.maximum(base[j], (valid*prior[j, records[ix, 2]]).max(-1))
                value = expit(peak.astype(float)*w[j]+b[j]).astype(np.float32)
                value[peak == full[j]] = raw[j]
                alarm.append(fixed[j]+(1.-fixed[j])*value.astype(float))
            outcome[:, j] = np.mean(alarm, axis=0) >= .5
        return outcome

    index = np.searchsorted(z['ids'], h)
    out = dict(groups=groups, h=h, action=a)
    for name, codes in choices.items():
        out['codes_'+name] = codes
        pred = np.stack([evaluate(codes, z['accepted'+q]) for q in ('', '_ties')], 1)
        check((pred[:, 0] <= pred[:, 1]).all(), 'tie order')
        if name in REFS:
            for t, q in enumerate(('', '_ties')):
                check(np.array_equal(pred[0, t], z[name+q][index, a]), 'reference '+name)
        out[name] = pred
    return out, list(choices)


def tally(pred, danger, remote):
    guarded = pred[:, :, danger].all(-1)
    removed = (~pred[:, :, ~danger]).sum(-1)
    other = (~pred[:, :, remote & ~danger]).sum(-1)
    return guarded, np.column_stack((removed, other))


def report(out, names, danger, remote):
    guard, reference = tally(out['hy'], danger, remote)
    threshold = np.array([20, 20, 13, 13])
    known = ((out['groups'] == [13, 806]).all(-1)).nonzero()[0].item()
    result = {}
    for k in names:
        guarded, saved = tally(out[k], danger, remote)
        keep = guarded.all(1)
        passed = keep & (saved >= threshold).all(1)
        comparable = keep & (saved >= reference).all(1)
        code = out['codes_'+k][:, known]
        row = dict(n=len(code), preserve_both=int(keep.sum()), both_gates=int(passed.sum()),
                   at_least_hy=int(comparable.sum()), known_codes=np.bincount(code, minlength=16).tolist(),
                   ranges=np.percentile(saved, [0, 50, 100], axis=0).tolist())
        if len(code) <= 16:
            row['cases'] = np.column_stack((guarded, saved)).astype(int).tolist()
        result[k] = row
    return result


def main(out, model, score, fit, density):
    deps = {key: pinned(out, path) for key, path in [('model', model), ('score', score),
                                                     ('fit', fit), ('density', density)]}
    check(deps == dict(model=PIN, score=SCORE, fit=ch.sh.sf.FROZEN, density=ch.tr.PINS['density']),
          'fixed references')
    for path in (model, fit):
        check(digest(path/'cases.npz') == json.loads((path/'done.json').read_bytes())
              ['files']['cases.npz'], 'receipt')
    sc = json.loads((score/'done.json').read_bytes())
    edits = sc['withdrawals']
    h, a = (np.array([r[key] for r in edits]) for key in ('history', 'action'))
    check(len(set(zip(h, a))) == len(h) == 41, 'change panel')
    with np.load(model/'cases.npz') as z, np.load(fit/'cases.npz') as old:
        data, names = simulate(z, old, density, h, a)
    files = {'cases.npz': ch.tr.signature_targets.save(out, 'cases.npz', **data)}
    truth = np.array([r['truth'] for r in edits])
    remote = np.array([r['remote'] for r in edits])
    check((truth == 'free').sum() == 40 and (truth == 'danger').sum() == 1
          and (remote & (truth == 'free')).sum() == 25, 'scope')
    summary = report(data, names, truth == 'danger', remote)
    passed = all(sc['gates'][k]['passes'] for k in ('hy', 'hy_ties'))
    check(passed == bool(summary['hy']['both_gates']), 'protocol conjunction')
    seal(out, **deps, files=files, script=digest(Path(__file__)), seed=RANDOM, draws=REPS,
         results=summary, hy_both=passed,
         columns=['preserve', 'preserve_ties', 'free_fixed', 'free_fixed_ties',
                  'remote_fixed', 'remote_fixed_ties'],
         scope='Post hoc frozen disputed set. Constant rows ordered by 4*36-index + 24-index. '
               'Ranges min, median, max on the last four counts. No generalization claim.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
