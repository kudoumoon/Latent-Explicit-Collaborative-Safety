"""M2. Score completed predictions only. Reference paid alarms are reported separately."""
import json
from pathlib import Path
import sys
import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import digest, check
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68L_evidence import dual
from .train import f, truth, FIELD, TARGET, MAP, OWNERS, EPOCHS, ARMS


def read(folder, seal_data, arm):
    rows = []
    for seed in f.SEEDS:
        key = f'{arm}_{seed}.npz'
        check(digest(folder/key) == seal_data['files'][key], key)
        with np.load(folder/key) as v:
            row = {k: v[k] for k in ('state', 'risk', 'site')}
        p, r, s = row['state'], row['risk'], row['site']
        check(p.shape == (39, 34, 4) and r.shape == (39, 34) and s.shape == (39, 34, 7800)
              and (p >= 0).all() and np.isfinite(s).all() and np.isfinite(r).all()
              and np.allclose(p.sum(-1), 1, atol=1e-6, rtol=0)
              and np.allclose(1-p[..., 0], r, atol=1e-6, rtol=0), 'joint distribution')
        rows.append(row)
    mean = {k: np.mean([d[k] for d in rows], 0, dtype=float).astype(np.float32) for k in rows[0]}
    for label, row in zip([*map(str, f.SEEDS), 'mean'], [*rows, mean], strict=True):
        yield label, row['risk'].astype(float), row['state'].astype(float), score.top_four(row['site'])


def profile(code, contact, alert):
    return dict(miss=int(((code > 0) & ~alert).sum()), free=int(((code == 0) & ~contact & alert).sum()),
                contact=int((contact & alert).sum()),
                by_state=[int(((code == c) & ~alert).sum()) for c in (1, 2, 3)])


def contrast(code, contact, new, old):
    return {key: dict(saved=int((mask & new & ~old).sum()), lost=int((mask & ~new & old).sum()))
            for key, mask in [('danger', code > 0), ('free', (code == 0) & ~contact),
                              ('contact', contact)]}


def paired(code, pairs, quads, alerts, risk=None, active=None):
    releases = [q for q in pairs if q['release']]
    hi = tuple(np.array([q[k] for q in releases]) for k in ('h', 'a'))
    lo = tuple(np.array([q[k] for q in releases]) for k in ('k', 'a'))
    check((code[hi] == 3).all() and (code[lo] == 1).all() and len(releases) == 18, 'releases')
    result = dict(keep=int((alerts[hi] & alerts[lo]).sum()),
                  lose=int((alerts[hi] & ~alerts[lo]).sum()))
    if active is not None:
        result.update(active_lower=int((active[hi] > active[lo]).sum()),
                      lower_and_kept=int(((active[hi] > active[lo]) & alerts[hi] & alerts[lo]).sum()))
    for kind, group in dual.layers(quads).items():
        result[kind] = dict(n=len(group), correct=sum(
            all(alerts[k] == (code[k] > 0) for k in dual.keys(q)) for q in group))
    h, j, d = np.where((code[:, None] > 0) & (code[None, :] == 0)
                       & (np.arange(39)[:, None, None]//3 == np.arange(39)[None, :, None]//3))
    check(len(h) == 90, 'switch set')
    result['both_correct'] = int((alerts[h, d] & ~alerts[j, d]).sum())
    if risk is not None:
        result['switch_order'] = int((risk[h, d] > risk[j, d]).sum())
    return result


def metrics(code, labels, action, sets, r, p, picks):
    y, contact = labels['y'], labels['contact']
    active = p[..., 2:].sum(-1)
    fixed = p[..., 1::2].sum(-1)
    check(np.max(np.abs(fixed-fixed[::3].repeat(3, 0))) < 1.e-5, 'fixed varied with history')
    truth_p = np.take_along_axis(p, code[..., None], -1)[..., 0]
    check((truth_p > 0).all(), 'underflow')
    alarm = r >= .5
    mask = labels['proxy'].reshape(39, 34, -1)
    rank = score.rank(mask, picks)
    out = {}
    for name, kind in [('moving', 1), ('static', 2)]:
        elig = (labels['kind'] == kind) & mask.any(-1)
        hit = elig & (rank > 0)
        out[name] = dict(n=int(elig.sum()), hit4=int(hit.sum()), joint4=int((alarm & hit).sum()))
    comparisons = score.comparisons(action, y, contact, r)
    brier = (r-y)**2
    nll = -np.log(truth_p)
    parents = []
    for h in range(0, 39, 3):
        s = slice(h, h+3)
        parents.append(dict(**profile(code[s], contact[s], alarm[s]), brier=float(brier[s].mean()),
                            nll=float(nll[s].mean())))
    out.update(**profile(code, contact, alarm), brier=float(brier.mean()), nll=float(nll.mean()),
               fixed_brier=float(((fixed-(code%2))**2).mean()),
               active_brier=float(((active-(code//2))**2).mean()),
               original=profile(code[:, 0], contact[:, 0], alarm[:, 0]), parents=parents,
               paired=paired(code, *sets, alarm, r, active), alt=comparisons['alt'],
               did=comparisons['did'])
    return out


def main(out, prep, target, owners, audit, dispute, field, folder):
    pins, pairs, quads, ledger = dual.inputs(prep, target, owners, audit, dispute, field)
    code = truth(target, owners/'owners.npz')
    with np.load(target) as t:
        labels = score.labels(t)
    with np.load(prep/'public.npz') as v:
        action = v['action']
    meta = json.loads((folder/'done.json').read_bytes())
    check((meta['public'], meta['field'], meta['target'], meta['owners'], meta['mapper']) ==
          (pins['public'], FIELD, TARGET, OWNERS, MAP) and meta['epochs'] == EPOCHS
          and meta['seeds'] == list(f.SEEDS) and meta['arms'] == list(ARMS), 'training seal')
    summary, saved, baseline = {}, {}, {}
    contact = labels['contact']
    data = dict(code=code, contact=contact)
    for name in dual.METHODS:
        alarm = np.array([ledger[k]['warning'][name] for k in np.ndindex(score.SHAPE)]).reshape(score.SHAPE)
        data[name] = alarm
        baseline[name] = dict(**profile(code, contact, alarm),
                              paired=paired(code, pairs, quads, alarm))
    for arm in ARMS:
        summary[arm] = {}
        for seed, r, p, picks in read(folder, meta, arm):
            stats = metrics(code, labels, action, (pairs, quads), r, p, picks)
            summary[arm][seed] = stats
            if seed == 'mean':
                data.update({arm+'_risk': r, arm+'_state': p, arm+'_picks': picks, arm: r >= .5})
                print(arm, stats['miss'], stats['free'], stats['paired'], flush=True)
    for ref in (*dual.METHODS, *ARMS[1:]):
        saved[ref] = contrast(code, contact, data['bound'], data[ref])
    with (out/'cases.npz').open('xb') as stream:
        np.savez(stream, **data)
    seal(out, methods=summary, references=baseline, versus=saved, sources=pins,
         train=digest(folder/'done.json'), files={'cases.npz': digest(out/'cases.npz')})


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
