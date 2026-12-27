"""C11-B2 scoring on sealed action logits. Fixed signs, unit of resampling and controls."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from experiments.E4_67C9_motion.metrics import LENGTH
from experiments.E4_67C9_motion.score import dispatch
from experiments.E4_67C10_evidence.risk_score import brief, score, transition
from wms.safemove import require
from wms.smb import Development
from .intake import digest, dump
from .risk_eval import absolute_details, uncertainty
from .value_predict import MARGIN, VOTES, PINS, SEEDS


def checks(z, y, gate, scenes):
    r = brief(score(z, y, gate, scenes))
    p = r['probability']
    require(p['pairs'] == 2942 and p['rectangles'] == 10893, 'pair alignment')
    info = absolute_details(z, y, gate, scenes)
    b = (LENGTH > 0) & (y == 1) & gate
    f = (LENGTH > 0) & (y == 0) & gate
    prob = expit(z)
    return dict(absolute=r['absolute'], main=r['main'], stability=info,
                block_brier=float(np.mean((1-prob[b])**2)), free_brier=float(np.mean(prob[f]**2)),
                history_pair=p['half_pair_mse'], interaction=p['quarter_rectangle_mse'])


def use_report(x, z, base, y, gate, fixed_score):
    active, effect = x[..., 0].astype(bool), x[..., 1]
    require(np.allclose(z-base, effect, atol=1e-10, rtol=0)
            and not np.any(effect[~active]), 'additive marginal consistency')
    added, pos, removed, neg, kept, retain, num = np.moveaxis(x[..., 2:9], -1, 0)
    require(np.allclose(z-fixed_score, pos-neg, atol=1e-10, rtol=0)
            and np.allclose(effect, pos+retain, atol=1e-10, rtol=0)
            and np.array_equal(active, (added+kept > 0)), 'added vs retained')
    slot = x[..., 9:]
    require(slot.shape[-1] == 12 and np.allclose(z-fixed_score, slot.sum(-1), rtol=0, atol=1e-10),
            'slot effects')
    valid = (LENGTH > 0) & gate & (y != 2)
    ref = (expit(fixed_score)-y)**2
    solo = (expit(fixed_score[..., None]+slot)-y[..., None])**2
    total = ref - (expit(z)-y)**2
    separate = (ref[..., None]-solo).sum(-1)
    out = dict(changed_slots=int(num[..., 0].sum()), capacity=len(num.reshape(-1, 34))*12,
               brier_joint_gain=float(total[valid].mean()), brier_solo_sum=float(separate[valid].mean()),
               brier_nonadditivity=float((total-separate)[valid].mean()))
    changed = np.abs(effect) > 1e-12
    error = (expit(z)-y)**2 - (expit(base)-y)**2
    for name, mask in [('dynamic', (y == 1) & gate), ('free', (y == 0) & gate), ('contact', y == 2)]:
        use = (LENGTH > 0) & mask
        out[name] = dict(n=int(use.sum()), active=int(active[use].sum()),
                         added_votes=int(added[use].sum()), removed_votes=int(removed[use].sum()),
                         kept_votes=int(kept[use].sum()), any_added=int((added[use] > 0).sum()),
                         any_removed=int((removed[use] > 0).sum()),
                         readout_changed=int(changed[use].sum()),
                         increased=int((effect[use] > 1e-12).sum()),
                         decreased=int((effect[use] < -1e-12).sum()))
        if name != 'contact':
            out[name].update(improved=int((error[use] < -1e-12).sum()),
                             harmed=int((error[use] > 1e-12).sum()))
    return out


def contrasts(scores, y, gate, scenes):
    def pair(new, old):
        d = transition(scores[new], scores[old], y, gate, scenes)
        return d

    methods = [k for k in scores if '__' not in k]
    single = {k+'-vs-fixed': pair(k, 'fixed') for k in methods if k != 'fixed'}
    templates = ['current', 'fixed', 'remove', 'prior', 'K_H_{}', 'address__H_{}',
                 'rgb_{}', 'Z_{}', 'ray_{}', 'shift_H_{}', 'global_H_{}', 'replace_{}']
    templates += [f'{a}{j}__H_'+'{}' for a in 'sdb' for j in [1, 2]]
    pooled = {}
    for name in templates:
        rows = []
        for seed in SEEDS:
            h = f'H_{seed}'
            old = name.format(seed)
            key = h+'-vs-'+old
            if key not in single:
                single[key] = pair(h, old)
            rows.append(single[key])
        scene = np.mean([r['by_scene'] for r in rows], axis=0)
        pooled[name.replace('{}', 'seed')] = dict(
            delta=float(np.mean([r['brier_delta'] for r in rows])),
            scene=uncertainty(scene), both_better=all(r['brier_delta'] < 0 and r['scene_delta'] < 0
                                                      for r in rows))
    return single, pooled


def main(out, root, prep, source, pin):
    require((source/'exit').read_text().strip() == '0' and digest(source/'done.json') == pin,
            'B2 sealed predictions')
    meta = json.loads((source/'done.json').read_bytes())
    require(meta['votes'] == VOTES and meta['margin'] == MARGIN
            and digest(prep/'done.json') == PINS['prep1']
            and digest(prep/'private.json') == json.loads((prep/'done.json').read_bytes())['mapping']
            and digest(source/'predictions.npz') == meta['scores']
            and digest(source/'details.npz') == meta['evidence']
            and digest(source/'address.json') == meta['address'], 'B2 origin')
    with np.load(source/'predictions.npz', allow_pickle=False) as f:
        raw = dict(f)
    require(sorted(raw) == meta['methods'] and len(raw) == 31*7+2+16, 'all methods')
    with np.load(source/'details.npz', allow_pickle=False) as f:
        d = dict(f)
    donors = d.pop('donors')
    require(len(d) == 16 and donors.shape == (2, 90), 'evidence coverage')
    for t, perm in enumerate(donors, 1):
        require(np.array_equal(raw['current'], raw['current'][perm]), 'terminal control')
        for key in d:
            require(np.array_equal(raw[key][perm], raw[f'b{t}__'+key]), 'crossed control')
    ix, y, gate, scenes = dispatch(Development(root, split='dev'), prep)
    scores = {k: v.ravel()[ix] for k, v in raw.items()}
    measures = {k: checks(v, y, gate, scenes) for k, v in scores.items()}
    evidence = {k: use_report(data.reshape(-1, 21)[ix], scores[k], scores['remove'], y, gate, scores['fixed'])
                for k, data in d.items()}
    single, pooled = contrasts(scores, y, gate, scenes)
    with (out/'evaluation.npz').open('xb') as f:
        np.savez(f, ix=ix, y=y, gate=gate, scene=np.array([list(dict.fromkeys(scenes)).index(s) for s in scenes]))
    report = dict(metrics=measures, contributions=evidence, paired=single, pooled=pooled)
    dump(out/'done.json', dict(source=pin, summary=dump(out/'summary.json', report),
                               private=digest(out/'evaluation.npz')))


if __name__ == '__main__':
    out, root, prep, source, pin = sys.argv[1:]
    main(Path(out), Path(root), Path(prep), Path(source), pin)
