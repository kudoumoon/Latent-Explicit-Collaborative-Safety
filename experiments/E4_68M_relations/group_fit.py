"""M50. OUT BANK DATA REFERENCE DENSITY M35FIT M35SCORE SITE.
Support-only learning. No global action outcomes or active mask at inference.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

from . import group_model as gm, group_bank as gb, aligned_score as sc
from .leverage import SEEDS, check, digest, load, pinned, seal
from .signature_targets import save

BANK = '1b710e956efcc1b4b7ca07e44cac8120d1355e48d431856acd51f0a4703683d0'
ARMS = sc.al.ARMS


def modes(arm):
    return [m for m in gm.BLOCKS if (m != 'wrong' or arm == 'hy') and
            (m != 'full' or arm != 'geometry')]


def replay(out, bank, data, ref, density, oldfit, oldscore):
    """Complete replay before reading any training targets."""
    ids, public = sc.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    v = sc.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    with load(out, bank, BANK) as z:
        values = {k: z[k] for k in z.files}
    index, fold, valid = (values[k] for k in ('index', 'fold', 'valid'))
    h, k = index.T
    use = fold[h] == k
    check(np.array_equal(ids, values['ids']) and np.array_equal(index, gb.roster(fold))
          and np.array_equal(h[use], np.arange(len(ids))), 'bank rows')
    arr = dict(ids=ids, action=v.action, valid=valid, fold=fold)
    gaps = {}
    with (load(out, ref, sc.al.c.ir.PINS['fit']) as z, load(out, oldfit, gb.ac.OLDFIT) as old,
          load(out, oldscore, gb.ac.OLDSCORE) as frozen):
        ctx = sc.sw.context(out, z, density, dict(ids=ids))
        check(np.array_equal(ids, old['ids']) and np.array_equal(ids, frozen['ids'])
              and np.array_equal(fold, z['fold'][ids]) and np.array_equal(valid, z['valid_site'][ids])
              and np.array_equal(values['source'][use].transpose(1, 0, 2), ctx['source']),
              'source identity')
        arr['fixed'] = ctx['fixed']
        meta = json.loads((density/'done.json').read_bytes())
        for arm in ARMS:
            offset = values[arm+'_offset']
            key = arm+'_joint'
            native = old[key]
            check(np.array_equal(offset[use], native), 'motion identity')
            expected = sc.sweep(v.point, v.plane, v.action, native)
            gap = sc.sweep(v.point[h], v.plane[h], v.action[h], offset)
            hit = (gap[use] < -.001) & valid[:, None]
            check(np.isfinite(gap).all() and np.array_equal(hit, (expected < -.001) & valid[:, None])
                  and np.array_equal(expected[:39], frozen[key+'_gap']), 'sweep replay')
            face = z[arm+'__hit'][ids].any(-1)
            laws = [sc.cs.sh.read_law(density, meta, f'{arm}_{s}', z['fold']) for s in SEEDS]
            risk, alarm = sc.cs.estimate([hit]*len(SEEDS), ctx['source'],
                                         [(a[ids], b[ids]) for a, b in laws], arr['fixed'], face)
            check(np.array_equal(risk, frozen['own_'+key+'_risk'])
                  and np.array_equal(alarm, frozen['own_'+key]), 'M35 alarm replay')
            gaps[arm] = gap
            arr[arm+'_face'] = face
            arr[arm+'_native'] = alarm
            arr[arm+'_native_risk'] = risk
            arr[arm+'_native_pick'] = frozen[key+'_pick']
            arr[arm+'_no_group'] = ~hit.any(-1)
            print(arm, 'M35 replay OK', int(hit.sum()), int(alarm.sum()), flush=True)
    return values, v.point, gaps, arr


def build(arm, values, xyz, gap):
    """Extract every group without access to the label file."""
    index = values['index']
    offset, prob, look = [values[arm+'_'+key] for key in ('offset', 'concentration', 'appearance')]
    wrong = values['shifted_appearance']
    all_prior = values['source'].mean(1)
    rows, inputs, members = [], [], []
    for i, (h, k) in enumerate(index):
        prior = all_prior[i]
        for a, bits in enumerate((gap[i] < -.001) & values['valid'][h]):
            if not bits.any():
                continue
            start = len(rows)
            for loc, edges in gm.groups(bits, xyz[h]):
                inputs.append(gm.features(loc, edges, xyz[h], prior, -gap[i, a], offset[i],
                                          prob[i], look[i], wrong[i]))
                rows.append((h, k, a, loc[prior[loc].argmax()], len(loc)))
                members.append(loc)
            check(np.array_equal(np.sort(np.concatenate(members[start:])), np.flatnonzero(bits)),
                  'support partition')
    return np.array(rows), np.stack(inputs), members


def train(arm, table, x, members, labels, arr):
    fold = arr['fold']
    h, k, a, pick, length = table.T
    held = fold[h] == k
    train_y = np.full(len(h), -2, int)
    for i in np.flatnonzero(~held):
        loc = members[i]
        check(h[i] < 39, 'outside training domain')
        train_y[i] = gm.target(labels[0][h[i], loc], labels[1][h[i], a[i], loc],
                               labels[2][h[i], a[i], loc])
    check(np.isfinite(x).all() and (train_y[held] == -2).all(), 'held labels')
    for key, val in dict(groups=table, features=x, labels=train_y, sites=np.concatenate(members),
                         held=held).items():
        arr[arm+'_'+key] = val
    summaries = {}
    for mode in modes(arm):
        name = arm+'_'+mode
        design = gm.select(x, mode)
        pred = np.full(held.sum(), np.nan)
        params, fits = [], []
        for j in range(4):
            tr = (k == j) & (train_y >= 0)
            test = k[held] == j
            check((fold[h[tr]] != j).all() and not (h[tr] >= 39).any(), 'training fold')
            theta, spec = gm.fit(design[tr], train_y[tr], h[tr])
            pred[test] = expit(design[held][test] @ theta[1:]+theta[0])
            params.append(theta)
            fits.append(dict(**spec, hist=np.unique(h[tr]).tolist(), known=int(tr.sum()),
                             positive=int(train_y[tr].sum()), unknown=int(((train_y == -1) & (k == j)).sum())))
        peak, winner = gm.collapse(pred, h[held], a[held], len(fold))
        check(np.array_equal(winner < 0, arr[arm+'_no_group']), 'support roster')
        arr[name+'_pick'] = np.where(winner >= 0, pick[held][winner], -1)
        arr[name+'_theta'] = np.stack(params)
        arr[name+'_prob'] = pred
        risk = arr['fixed']+(1-arr['fixed'])*peak
        arr[name+'_risk'] = risk
        arr[name] = (risk >= .5) | arr[arm+'_face']
        summaries[mode] = fits
    changed = (np.abs(gm.select(x, 'relation')-gm.select(x, 'reversed')) > 1.e-10).any(1)
    return dict(fits=summaries, groups=int(held.sum()), multiple=int((length[held] > 1).sum()),
                order_changed=int(changed[held].sum()), empty=int(arr[arm+'_no_group'].sum()))


def main(out, bank, data, ref, density, oldfit, oldscore, site):
    torch.set_num_threads(3)
    values, xyz, gaps, arr = replay(out, bank, data, ref, density, oldfit, oldscore)
    check(pinned(out, site) == sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site labels')
    with np.load(site/'sites.npz') as z:
        check(np.array_equal(arr['fold'][:39], z['fold']) and
              all(len(np.unique(z['fold'][z['component'] == c])) == 1 for c in np.unique(z['component'])),
              'F3 folds')
        labels = z['masks_active'], z['lower_m'], z['upper_m']
    summary = {}
    for arm in ARMS:
        table, x, members = build(arm, values, xyz, gaps[arm])
        summary[arm] = train(arm, table, x, members, labels, arr)
        print('trained', arm, len(table), flush=True)
    sha = save(out, 'cases.npz', **arr)
    seal(out, files={'cases.npz': sha}, script=digest(Path(__file__)), model=digest(Path(gm.__file__)),
         bank=BANK, oldfit=gb.ac.OLDFIT, oldscore=gb.ac.OLDSCORE, transfer=sc.al.c.ir.PINS['fit'],
         density=sc.al.transfer.PINS['density'], site=sc.al.c.SITE, summary=summary,
         scope='Training groups only. Labels -2 held, -1 unknown. Table columns history index, '
               'fold model, action, selected location, group length. Probabilities only for held rows.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
