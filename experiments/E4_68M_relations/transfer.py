"""M18. Run frozen M16c and M17 on train-only histories. No target arrays.

OUT DATA GROUP PREP CAP IDENTITY DENSITY STATIC SURFACE PAIR B1 B2 B3 B4
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import density, rigid_field as rf, rigid_fit as base, signature_fit as sf
from . import surface_track as st, transfer_bank as tb, wide, wide_bank, signature_targets

PINS = dict(identity=sf.PARENT,
            density='ed2c299d5998f8f4759c2204a9b85e2faecdf17c4729dcf7ed3f73df0d0f28d1',
            static='604cbd4e5f4e96ef73e5df560301a33ff0ffcfbd62e2df2679135dadc322cb9e',
            surface='baafde310723e591131778d5a60a7c37e8a0332a8b346bbc29ad76662f4570d9',
            pair='ba8eaa01b0f41d690e028d6f43293cf5f0725d2008180afbc37840a1197dec5f')
METHODS = ('fixed', *rf.ARMS, *(a+'_pair' for a in rf.ARMS), 'equal_surface',
           'geometry_zero', 'geometry_recent')
ARMS = (*rf.ARMS, 'geometry_zero', 'geometry_recent')


def eligible(pose):
    check(pose.ndim == 4 and pose.shape[1:] == (49, 4, 4) and np.isfinite(pose).all(),
          'observation poses')
    return (np.abs(pose[:, 24:]-np.eye(4)) <= 1.e-8).all((1, 2, 3))


def inputs(out, data, group, folders):
    meta = {}
    for key, path in folders.items():
        check(sf.curve.pinned(out, path) == PINS[key], 'pin '+key)
        meta[key] = json.loads((path/'done.json').read_bytes())
        if key in ('static', 'surface', 'pair'):
            check(digest(path/'cases.npz') == meta[key]['files']['cases.npz'], 'cases '+key)
    check(digest(data/'done.json') == wide.DATA and digest(group/'done.json') == wide.GROUP,
          'M3 edition')
    check(digest(data/'public.npz') == json.loads((data/'done.json').read_bytes())['public']
          and digest(group/'partition.npz') == json.loads((group/'done.json').read_bytes())
          ['files']['partition.npz'], 'M3 material')
    with np.load(data/'public.npz') as v, np.load(group/'partition.npz') as p:
        x = {k: v[k] for k in (*wide.FIELDS, 'rgb')}
        fold = p['fold']
        check(fold.shape == (195,) and set(fold) == set(range(4)), 'group order')
        for k in range(4):
            check(np.array_equal(p['core'][k], (fold != k) & (np.arange(195) < 39)),
                  'old fit inclusion')
    mask = eligible(x['pose'])
    check(mask.sum() == 162 and mask[:39].all(), 'stationary histories')
    return x, fold, mask, meta


def fixed_scores(x, model, fold, ok):
    ix = np.flatnonzero(ok)
    fixed = np.full((len(ok), 34), np.nan)
    features = tb.stable({k: v[ix] for k, v in x.items()})
    with np.load(model/'cases.npz') as z:
        check(np.allclose(features[:39], z['input_stable'], atol=1.e-10, rtol=0),
              'stable prefix')
        for k in range(4):
            group = fold[ix] == k
            fixed[ix[group]] = tb.score_fixed(features[group], z, k)
        prior = z['stable_fixed']
        check(np.allclose(prior, fixed[None, :39], atol=1.e-10, rtol=0)
              and np.array_equal(prior.mean(0) >= .5, fixed[:39] >= .5), 'fixed predictions')
    return fixed


def calibrated(peak, law):
    w, b = law['weight'][0, 0], law['bias'][0]
    return (peak.double()*w.to(peak.device)+b.to(peak.device)).sigmoid().float()


def model_inputs(public, native, rows, device):
    sub = {k: a[rows] for k, a in public.items()}
    bank = sf.tb.build(sub, device)
    hidden = wide_bank.select(native, rows, device)
    return bank, rf.observations(sub, hidden, bank)


def store_row(container, rows, fields):
    for key, value in fields.items():
        a = value.detach().cpu().numpy()
        check(len(rows) == len(a) and np.isfinite(a).all(), 'invalid row '+key)
        if key not in container:
            container[key] = np.full((195, *a.shape[1:]), np.nan if a.dtype.kind == 'f'
                                     else False, dtype=a.dtype)
        container[key][rows] = a


@torch.no_grad()
def predict(rows, bank, obs, seed, k, fold, folders, meta):
    tr = np.flatnonzero(fold[:39] != k)
    te = np.flatnonzero(fold[:39] == k)
    device = bank.xyz.device
    identity = sf.recover(folders['identity'], meta['identity'], seed, k, 'geometry', tr, te, device)
    source = identity(None, bank)[0]
    fields = {f'source_{seed}': source.sigmoid()}
    for arm in rf.ARMS:
        ck = sf.witness_edit.checkpoint(folders['density'], meta['density'],
                                        f'{arm}_{seed}_{k}', tr, te)
        check((ck['arm'], ck['seed'], ck['fold']) == (arm, seed, k), 'fit alignment')
        net = density.Density(arm, **ck['state']).to(device)
        delta, vote = net.weights(obs, source, bank.xyz, np.arange(len(rows)))
        valid = bank.valid & obs.visibility.any(-1).all(1)
        paths = {arm: delta}
        if arm == 'geometry':
            # The exact last six ray measurements must exist for every valid site.
            check((bank.available[:, :, 3] | ~bank.valid).all(), 'recent speed availability')
            paths.update(geometry_zero=torch.zeros_like(delta),
                         geometry_recent=bank.motion[:, :, 3].transpose(1, 2))
        fields[f'{arm}_{seed}_vote'] = vote
        fields[f'{arm}_{seed}_delta'] = delta
        for name, d in paths.items():
            q = rf.support(bank, source, d, valid)
            fields[f'{name}_{seed}_hit'] = q > 0
            fields[f'{name}_{seed}_prob'] = calibrated(q.amax(-1), ck['laws']['point'])
    fields['valid_site'] = valid
    return fields


def match_core(arrays, folder, meta):
    errors = {}
    for arm in rf.ARMS:
        for seed in st.SEEDS:
            tag = f'{arm}_{seed}'
            name = tag+'.npz'
            check(digest(folder/name) == meta['files'][name], 'prefix hash')
            pred = arrays[tag+'_prob'][:39]
            with np.load(folder/name) as z:
                q = arrays[tag+'_hit'][:39]*arrays[f'source_{seed}'][:39, None]
                fields = dict(point_support=q, point_motion=arrays[tag+'_delta'][:39],
                              point_activity=pred, vote=arrays[tag+'_vote'][:39])
                diff = {k: float(np.abs(z[k]-v).max()) for k, v in fields.items()}
                check(max(diff.values()) <= 1.e-6 and
                      np.array_equal(z['point_support'] > 0, q > 0)
                      and np.array_equal(z['point_activity'] >= .5, pred >= .5),
                      'M16c replay '+tag+' '+str(diff))
                errors[tag] = diff
    return errors


def infer(rows, fold, public, native, folders, meta, device, arrays):
    # Keep batch boundaries at native six-history boundaries in the original prefix.
    bank, obs = model_inputs(public, native, rows, device)
    for seed in st.SEEDS:
        for k in np.unique(fold[rows]):
            where = np.flatnonzero(fold[rows] == k)
            fields = predict(rows, bank, obs, seed, int(k), fold, folders, meta)
            store_row(arrays, rows[where], {key: v[where] for key, v in fields.items()})


def screen(point, shared, available):
    """Screening preserves existing alerts. Store coverage separately."""
    check(point.dtype == shared.dtype == available.dtype == bool
          and shared.shape == point.shape and available.shape == point.shape[:1]
          and not shared[~available].any(), 'invalid positive')
    return (point | shared).astype(np.int8)


def surfaces(x, ok, arrays, folder):
    y, u = np.divmod(np.arange(1560), 52)
    uv = np.stack([12*u+6, 12*y+6, np.ones_like(y)], -1)
    rays = uv @ np.linalg.inv(x['k'].astype(float)).transpose(0, 2, 1)
    z = x['z'].astype(float).reshape(195, 49, 1560)
    ix = np.flatnonzero(ok)
    votes = {arm: np.mean([arrays[f'{arm}_{s}_vote'][ix] for s in st.SEEDS],
                          axis=(0, 2)) for arm in rf.ARMS}
    states = {}
    for j, i in enumerate(ix):
        row, state = st.solve(z[i, 24:], rays[i], x['action'][i].astype(float),
                              {a: w[j] for a, w in votes.items()})
        states[int(i)] = state
        for key, v in row.items():
            if key not in arrays:
                a = np.asarray(v)
                arrays[key] = np.full((195, *a.shape), np.nan if a.dtype.kind == 'f'
                                      else False, dtype=a.dtype)
            arrays[key][i] = v
        if (j+1)%20 == 0:
            print('transport', j+1, flush=True)
    with np.load(folder/'cases.npz') as z:
        for k in z.files:
            check(np.array_equal(z[k], arrays[k][:39], equal_nan=True), 'M17 replay '+k)
    return states


def decisions(ok, fixed, arrays, pairfolder):
    # Coverage for equal_surface. The individual rows keep method-specific coverage.
    arrays.update(eligible=ok, fixed_prob=fixed, surface_available=arrays['equal__available'])
    fixed_hits = fixed >= .5

    def publish(name, x):
        arrays[name] = np.where(ok[:, None], x, -1).astype(np.int8)

    publish('fixed', fixed_hits)
    equal = arrays['equal__hit'].any(-1) | fixed_hits
    publish('equal_surface', np.where(arrays['surface_available'][:, None] | fixed_hits,
                                      equal, -1))
    with np.load(pairfolder/'cases.npz') as old:
        for arm in ARMS:
            prob = np.stack([arrays[f'{arm}_{s}_prob'].astype(float) for s in st.SEEDS])
            p = (fixed[None]+(1.-fixed[None])*prob).mean(0)
            check(np.isfinite(p[ok]).all() and ((p[ok] >= 0) & (p[ok] <= 1)).all(),
                  'risk range')
            arrays[arm+'_risk'] = p
            first = p >= .5
            check((first >= fixed_hits).all(), 'suppressed fixed')
            publish(arm, first)
            if arm in rf.ARMS:
                pub = screen(first, arrays[arm+'__hit'].any(-1), arrays[arm+'__available'])
                publish(arm+'_pair', pub)
                oldcode = old[f'stable_{arm}_{arm}_risk']
                check(np.array_equal(first[:39], (oldcode & 1) != 0)
                      and np.array_equal(pub[:39], (oldcode & 3) != 0), 'M17b alarm '+arm)


def batches_for(fold, ok):
    yield from (np.arange(i, min(i+6, 39)) for i in range(0, 39, 6))
    for k in range(4):
        group = np.flatnonzero((fold == k) & ok & (np.arange(len(ok)) >= 39))
        yield from (group[i:i+6] for i in range(0, len(group), 6))


@torch.no_grad()
def main(out, data, group, prep, cap, identity, density_fit, static, surface, pair, *batches):
    device = base.setup()
    folders = dict(identity=identity, density=density_fit, static=static, surface=surface,
                   pair=pair)
    x, fold, ok, meta = inputs(out, data, group, folders)
    fixed = fixed_scores(x, static, fold, ok)
    print('fixed prefix reproduced', flush=True)
    native = wide_bank.load_bank(data, prep, cap, batches)
    arrays = dict(fold=fold)
    seen = np.zeros(len(ok), int)
    for rows in batches_for(fold, ok):
        infer(rows, fold, x, native, folders, meta, device, arrays)
        seen[rows] += 1
        print('sites', seen.sum(), 'of', ok.sum(), flush=True)
        if seen.sum() == 39:
            errors = match_core(arrays, density_fit, meta['density'])
            print('point replay', errors, flush=True)
    del native
    check(np.array_equal(seen, ok.astype(int)), 'one prediction per history')
    states = surfaces(x, ok, arrays, surface)
    decisions(ok, fixed, arrays, pair)
    files = {'cases.npz': signature_targets.save(out, 'cases.npz', **arrays)}
    seal(out, data=wide.DATA, group=wide.GROUP, parents=PINS, methods=METHODS,
         batches=[digest(p/'done.json') for p in (prep, cap, *batches)], seeds=st.SEEDS,
         script=digest(Path(__file__)), files=files, replay=errors, states=states,
         excluded=np.flatnonzero(~ok).tolist(), max_allocated=torch.cuda.max_memory_allocated(),
         scope='Training-side frozen transfer. Missing = -1. Neither quiet nor missing '
               'certifies clearance. surface_available refers to the equal-weight control.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
