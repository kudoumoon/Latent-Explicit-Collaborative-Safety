"""M45 OUT DATA M35FIT TRANSFER DENSITY IDENTITY CLOCK SITE CAP B1 B2 B9 B10.

Reconstruct each outer fold separately. Calibrate on observed, centred
material relationships in training folds.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import aligned_consequence as al, action_contrast as ac, path_coupling as pc
from .leverage import SEEDS, check, digest, load, pinned, seal
from .signature_targets import save

ARMS = al.ARMS
MODES = ('mirror', 'raw', 'diagonal', 'reverse', 'uniform', 'rankone', 'learned')
RIDGE = .001


def rotation_vector(point, delta, weight):
    """Return rotations from past to present. Shapes [N,3], [T,N,3], [T,N]."""
    check(delta.shape == (*weight.shape, 3) and point.shape == (weight.shape[1], 3)
          and np.isfinite(weight).all() and (weight >= 0).all()
          and (weight.sum(-1) > 0).all(), 'rotation inputs')
    mass = weight/weight.sum(-1, keepdims=True)
    old = point+delta
    x = old-(mass[..., None]*old).sum(1, keepdims=True)
    y = point-(mass[..., None]*point).sum(1, keepdims=True)
    cov = (mass[..., None]*x).swapaxes(1, 2) @ y
    u, s, vt = np.linalg.svd(cov)
    reflected = np.linalg.det(u @ vt) < 0.
    check((s[:, 1] > 1.e-10*s[:, 0]).all() and
          not (reflected & (s[:, 1]-s[:, 2] <= 1.e-10*s[:, 0])).any(), 'ambiguous rotation')
    vt[reflected, -1] *= -1.
    rotation = (u @ vt).swapaxes(1, 2)
    vectors = Rotation.from_matrix(rotation).as_rotvec()
    check(np.isfinite(vectors).all() and np.all(np.linalg.norm(vectors, axis=1) < np.pi-1.e-10),
          'axis ambiguity')
    return vectors, float((s[:, 1]/s[:, 0]).min())


def matrices(vectors):
    return Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(*vectors.shape, 3)


def centred_targets(point, past, mask, indices):
    """Constrain identifiable directions without choosing an arbitrary twist."""
    size = int(mask[indices].sum(-1).max())
    q = np.zeros((len(indices), 3, size, 3))
    p = np.zeros((len(indices), 1, size, 3))
    for i, h in enumerate(indices):
        m = mask[h]
        current = point[h, m]
        history = past[h][:, m]
        current = current-current.mean(0)
        scale = np.linalg.norm(current)
        check(np.isfinite(scale) and scale > 0., 'empty target spread')
        p[i, 0, :len(current)] = current/scale
        q[i, :, :len(current)] = (history-history.mean(1, keepdims=True))/scale
    check(np.isfinite(q).all(), 'invalid observations')
    return q, p


def exp_rotation(v):
    a, b, c = v.unbind(-1)
    z = torch.zeros_like(a)
    skew = torch.stack((z, -c, b, c, z, -a, -b, a, z), -1).unflatten(-1, (3,3))
    return torch.matrix_exp(skew)


def calibrate(x, targets, diagonal):
    past, current = map(torch.from_numpy, targets)
    source = torch.from_numpy(x)
    beta = torch.nn.Parameter(source.new_zeros(3 if diagonal else (3, 3)))
    optimiser = torch.optim.LBFGS([beta], max_iter=64, line_search_fn='strong_wolfe',
                                  tolerance_grad=1.e-8, tolerance_change=1.e-11)
    trace = []

    def closure():
        optimiser.zero_grad(set_to_none=True)
        matrix = beta.diag() if diagonal else beta
        r = exp_rotation(matrix @ source)
        alignment = (past @ r.transpose(-1,-2)-current).square().sum((-1,-2)).mean()
        loss = alignment+RIDGE*beta.square().sum()
        loss.backward()
        trace.append([loss.item(), alignment.item(), beta.grad.norm().item()])
        return loss

    optimiser.step(closure)
    closure()
    check(np.isfinite(trace).all() and trace[-1][0] <= trace[0][0]+1.e-11, 'calibration')
    matrix = beta.diag() if diagonal else beta
    return matrix.detach().numpy(), dict(trace=trace, iterations=optimiser.state[beta]['n_iter'])


def compress(matrix, x):
    predicted = matrix @ x
    values, axes = np.linalg.eigh((predicted @ predicted.swapaxes(1, 2)).sum(0))
    check(values[-1]-values[-2] > 1.e-10*values[-1], 'rank one projection not unique')
    return np.outer(axes[:, -1], axes[:, -1]) @ matrix, values.tolist()


def checkpoints(identity, density, fold, dev):
    sf = al.transfer.sf
    meta, stored = [json.loads((p/'done.json').read_bytes()) for p in (identity, density)]
    nets, vote = {}, {}
    for k in range(4):
        tr, te = [np.flatnonzero(use) for use in (fold[:39] != k, fold[:39] == k)]
        for seed in SEEDS:
            nets[k, seed] = sf.recover(identity, meta, seed, k, 'geometry', tr, te, dev)
            for arm in ARMS:
                ck = sf.witness_edit.checkpoint(density, stored, f'{arm}_{seed}_{k}', tr, te)
                check((ck['arm'], ck['seed'], ck['fold']) == (arm, seed, k), 'weight source')
                vote[k, seed, arm] = ck['state']['vote'].to(dev)
    return nets, vote


@torch.no_grad()
def reconstruct(public, point_grid, folders, nets, vote, params, valid, fold, previous, saved_vote, dev):
    vectors = {key: np.empty((39, 3, 3)) for key in params}
    replay = np.zeros(2)
    minimum = 1.
    seen = []
    for h, raw in al.c.ir.stream(np.arange(39), folders):
        check(h == len(seen), 'order')
        seen.append(h)
        bank, obs = al.inputs(public, raw, h, dev)
        usable = bank.valid[0] & obs.visibility[0].any(-1).all(0)
        check(np.array_equal(usable.cpu().numpy(), valid[h]), 'valid')
        point = point_grid[h]
        sources = {key: net(None, bank)[0] for key, net in nets.items()}
        for arm in ARMS:
            x = al.features(obs, arm).double()
            for k in range(4):
                theta = torch.as_tensor(params[arm, k], device=dev)
                prob = al.transfer.rf.normalise(x @ theta, obs.visibility[0])
                delta = (prob[..., None]*obs.offset[0]).sum(-2).float().cpu().numpy()
                votes = []
                for seed in SEEDS:
                    features = al.density.trust_features(obs, sources[k, seed], bank.xyz, [0], arm)
                    prob = al.transfer.rf.normalise(features.double() @ vote[k, seed, arm],
                                                    obs.visibility.any(-1))
                    votes.append(prob[0].cpu().numpy())
                w = np.mean(votes, axis=0)
                if fold[h] == k:
                    replay = np.maximum(replay, [np.abs(delta-previous[arm][h]).max(),
                                                 np.abs(w-saved_vote[arm][h]).max()])
                vector, ratio = rotation_vector(point, delta, w*valid[h])
                vectors[arm, k][h] = vector
                minimum = min(minimum, ratio)
            del x
        if h % 5 == 0:
            print('rebuild', h, replay, flush=True)
    check(len(seen) == 39 and np.max(replay) <= 1.e-6, 'M35 displacement and M18 votes')
    return vectors, replay.tolist(), minimum


def fit(point, vectors, previous, weight, valid, fold, past, mask):
    results, reports, auxiliary = {}, {}, {}
    for arm in ARMS:
        raw, uniform, quality = [], [], []
        for p, d, w, v in zip(point, previous[arm], weight[arm], valid, strict=True):
            a, q = rotation_vector(p, d, w*v)
            b, r = rotation_vector(p, d, np.broadcast_to(v.astype(float), w.shape))
            raw.append(a)
            uniform.append(b)
            quality.append([q, r])
        raw = np.stack(raw)
        auxiliary[arm+'_quality'] = np.asarray(quality)
        corrected, separate, single = [np.full_like(raw, np.nan) for _ in range(3)]
        for k in range(4):
            train = np.flatnonzero(fold[:39] != k)
            test = np.flatnonzero(fold == k)
            x = vectors[arm, k][train]
            targets = centred_targets(point, past, mask, train)
            full, record = calibrate(x, targets, False)
            diag, simple = calibrate(x, targets, True)
            rankone, spectrum = compress(full, x)
            corrected[test] = full @ raw[test]
            separate[test] = diag @ raw[test]
            single[test] = rankone @ raw[test]
            reports[f'{arm}_{k}'] = dict(train=train.tolist(), apply=test.tolist(),
                                         matrix=full.tolist(), diagonal=diag.tolist(),
                                         rankone=rankone.tolist(),
                                         full=record, separate=simple, spectrum=spectrum)
            auxiliary[f'{arm}_{k}_train'] = x
        for mode, v in [('mirror', np.zeros_like(raw)), ('raw', raw), ('uniform', np.stack(uniform)),
                        ('diagonal', separate), ('rankone', single),
                        ('learned', corrected), ('reverse', -corrected)]:
            check(np.isfinite(v).all(), 'angle')
            results[arm+'_'+mode] = matrices(v)
    return results, reports, auxiliary


def main(out, data, oldfit, reference, density, identity, clock, site, cap, *batches):
    ids, public = al.c.ir.public_inputs(data)
    for directory, pin in ((oldfit, ac.OLDFIT), (identity, al.transfer.PINS['identity']),
                           (density, al.transfer.PINS['density']), (clock, al.CLOCK), (site, al.c.SITE)):
        check(pinned(out, directory) == pin, 'prior receipt')
    meta = json.loads((oldfit/'done.json').read_bytes())
    captures = [digest(cap/'done.json'), *(pinned(out, b) for b in batches)]
    check(captures == meta['captures'] and meta['script'] == digest(Path(al.__file__)), 'M35')
    with load(out, reference, al.c.ir.PINS['fit']) as ref, load(out, oldfit, ac.OLDFIT) as old:
        fold, valid = ref['fold'][ids], ref['valid_site'][ids]
        check(np.array_equal(ids, old['ids']) and np.array_equal(ids[:39], np.arange(39))
              and np.array_equal(fold, old['fold']), 'development')
        previous = {a: old[a+'_joint'] for a in ARMS}
        saved = {a: np.mean([ref[f'{a}_{s}_vote'][ids] for s in SEEDS], 0) for a in ARMS}
    check(digest(clock/'material.npz') == json.loads((clock/'done.json').read_bytes())['files']['material.npz'],
          'material')
    with np.load(clock/'material.npz') as obj:
        mask, past = obj['mask'], obj['past']
        check(np.array_equal(fold[:39], fold[:39:3].repeat(3)) and (valid[:39] | ~mask).all(), 'F3')
    dev = al.c.ir.tr.base.setup()
    params = pc.weights(oldfit, meta, fold)
    nets, vote = checkpoints(identity, density, fold, dev)
    inputs = {k: v[ids] for k, v in public.items()}
    point = al.c.ray.estimate(dict(inputs, valid=inputs['z'] > 0)).point
    vectors, replay, minimum = reconstruct(public, point, (cap, *batches), nets, vote, params,
                                           valid, fold, previous, saved, dev)
    torch.set_num_threads(2)
    results, reports, aux = fit(point, vectors, previous, saved, valid, fold, past, mask)
    files = {'cases.npz': save(out, 'cases.npz', ids=ids, fold=fold, valid=valid, **results),
             'training.npz': save(out, 'training.npz', **aux)}
    seal(out, files=files, script=digest(Path(__file__)), oldfit=ac.OLDFIT, oldscore=ac.OLDSCORE,
         fit=al.c.ir.PINS['fit'], clock=al.CLOCK, site=al.c.SITE, density=al.transfer.PINS['density'],
         identity=al.transfer.PINS['identity'], captures=captures, replay=replay, minimum=minimum,
         ridge=RIDGE, fits=reports, max_allocated=torch.cuda.max_memory_allocated(),
         scope='F3 training, outer-fold reconstruction and public history inference only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
