"""D1 trusted coordinator. No development reference or paired dev inputs."""
import csv
import json
import resource
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from experiments.E4_67C9_motion.design import actions
from experiments.E4_67C9_motion.fit import ledger, load, supervise
from experiments.E4_67C9_motion.residual import scene_folds
from wms.safemove import require
from wms.smb import Development
from .intake import digest, dump
from .ray_extract import read_one, PINS, KEYS
from .risk_learn import fit, _standardize
from .risk_dot import audited

GROUPS = (('P', 'L', 'G0', 'T', 'G'), ('P_H', 'P_Z', 'G_static', 'G_static_H'),
          ('G_H', 'G_support', 'G_global_H'), ('G_rgb', 'G_Z', 'G_shift_H'))
METHODS = sum(GROUPS, ())


def geometry(prep, dirs):
    with Path('docs/goal/E4_67C9/A/runs.csv').open() as f:
        pins = {r['task']: r['evidence_sha256'] for r in csv.DictReader(f)}
    require(digest(prep/'done.json') == PINS['prep1'], 'C9 dispatch')
    meta = json.loads((prep/'done.json').read_bytes())
    require(digest(prep/'private.json') == meta['mapping'], 'training order')
    for i, d in enumerate(dirs):
        require(digest(d/'done.json') == pins[f'c927geo{i}a'], 'C9 physical input')
    return load(ledger(dirs, meta['geo']), exclude=('sites',))


def supervision(root, prep, action):
    y = supervise(root, prep, action)
    mapping = json.loads((prep/'private.json').read_bytes())
    training = Development(root, split='train').roster('counterfactual')
    catalog = {r['trial']: r for r in training}
    scenes, groups = [], {}
    for i in range(len(y)):
        row = catalog[mapping[f'{i:03d}']['trial']]
        groups.setdefault(row['group'], []).append(i)
        scenes.append(row['scene'])
    require(len(set(scenes)) == 61 and len(groups) == 77
            and (y == 1).sum() == 481 and (y == 0).sum() == 7036, 'train census')
    return y, np.array(list(groups.values())), scene_folds(scenes)


def read_rays(folder, pin):
    require((folder/'exit').read_text().strip() == '0' and digest(folder/'done.json') == pin,
            'D0 seal')
    d = json.loads((folder/'done.json').read_bytes())
    require(d['inputs'] == PINS and digest(folder/'addresses.json') == d['addresses']
            and set(d['records']) == set(KEYS), 'D0 scope')
    source = [read_one(folder, key, d['records'][key]) for key in KEYS]
    return {k: np.stack([x[k] for x in source]) for k in source[0]}


def design(name, geo, rays):
    require(name in METHODS, 'unknown method')
    a = actions(geo['actions'])[0]
    path = [a]
    if name.startswith('G'):
        m = np.stack([geo['velocity'], geo['accel']], -1)
        require(not np.isinf(m).any(), 'infinite overlap')
        valid = np.isfinite(m)
        path.extend([geo['local'], np.where(valid, np.tanh(m/.2), 0.), ~valid])
    if name == 'G0':
        return np.concatenate(path, -1), 0

    def probe(k):
        x = rays[k]
        if name.startswith('G_static'):
            # v=(0,0) is number four in the fixed 3x3 bank.
            return x.reshape(*a.shape[:2], 4, 9, -1)[..., 4, :].reshape(*a.shape[:2], -1)
        return x

    path.extend([probe('position'), probe('last_position')])
    if not name.startswith('P'):
        path.append(probe('last_depth'))
    if name.startswith('G') or name == 'T':
        path.append(probe('depth'))
    key = dict(G_H='H', G_Z='Z', G_rgb='rgb', G_global_H='global_H', G_shift_H='shift_H',
               P_H='H', P_Z='Z', G_static_H='H').get(name)
    width = 0
    if name == 'G_support':
        path.append(rays['H'][..., ::2])
    if key:
        path.append(probe(key))
        width = path[-1].shape[-1]
    return np.concatenate(path, -1), width


def train(out, root, prep, feature_root, pin, part, directories, *, native=False):
    start = perf_counter()
    geo = geometry(prep, directories)
    rays = read_rays(feature_root, pin)
    a = geo['actions']
    require(np.array_equal(a, rays['actions']), 'D0 action order')
    y, triads, fold = supervision(root, prep, a)
    n = len(y)
    lengths = np.linalg.norm(a, axis=-1)
    summary = {}
    for name in GROUPS[part]:
        x, width = design(name, geo, rays)
        require(np.isfinite(x).all() and x.dtype == np.float64, 'predictor dtype')
        prefix = (211 if name.startswith('G') else 7) if native else None
        if native:
            reference = design('G0', geo, rays)[0] if name.startswith('G') else actions(a)[0]
            require(np.array_equal(reference, x[..., :prefix]), 'inconsistent feature prefix')
        models, audit = fit(x, y, triads, lengths, fold, native_start=prefix)
        require([audit[k] for k in ('candidates', 'pairs', 'rectangles')]
                == [7517, 7504, 27781], 'D1 comparison counts')
        data = {}
        centre, inv, _ = _standardize(x[:n][y >= 0].copy(), native_start=prefix)
        if native:
            audit['native_start'] = prefix
            tail = x[n:, :, prefix:]
            if tail.size:
                active = inv[prefix:] > 0
                require((inv[prefix:][active] == 1.).all(), 'unexpected rescaling')
                maximum = abs((tail-centre[prefix:])*inv[prefix:]).max(axis=(0, 1))
                require(maximum.max() <= 2.00000001, 'bounded development inputs')
                audit['native_peak'] = float(maximum.max())
                drift = (tail.max((0, 1)) > x[:n, :, prefix:].max((0, 1))) | (
                    tail.min((0, 1)) < x[:n, :, prefix:].min((0, 1)))
                audit['frozen_extrapolated'] = int((~active & drift).sum())
        ood = np.abs((x[n:]-centre)*inv).max(axis=(0, 1))
        col = int(ood.argmax())
        audit['scale_diagnostic'] = dict(column=col, train_mean=float(centre[col]),
                                        inverse_std=float(inv[col]), dev_abs_max=float(ood[col]))
        numeric = audit['arithmetic'] = {}
        for branch, model in models.items():
            scores, stats = audited(x[n:], model.beta, model.intercept)
            numeric[branch] = stats
            j = stats['largest_column']
            observed = x[:n, :, j][y >= 0]
            stats['training_range'] = [float(observed.min()), float(observed.max())]
            stats['peak_terms'] = (np.abs(x[n:]).max(axis=(0, 1))*abs(model.beta)).tolist()
            stats['evaluation_range'] = [float(x[n:, :, j].min()), float(x[n:, :, j].max())]
            require(scores.shape == (90, 34) and np.isfinite(scores).all(), 'predictions')
            if branch == 'relative' and name in ('P', 'L'):
                require(not np.any(scores), 'unidentified relative intercept')
            data[branch] = scores
            data[branch+'_weight'] = np.r_[model.intercept, model.beta]
            if width:
                part_score, numeric[branch+'_content'] = audited(x[n:, :, -width:], model.beta[-width:])
                data[branch+'_content'] = part_score
            if name == 'G_H':
                alternate = x[n:].copy()
                alternate[:, :, -width:] = rays['shift_H'][n:]
                data[branch+'_shift'], numeric[branch+'_shift'] = audited(
                    alternate, model.beta, model.intercept)
        with (out/(name+'.npz')).open('xb') as f:
            np.savez(f, **data)
        summary[name] = dict(scores=digest(out/(name+'.npz')), fit=dump(out/(name+'.json'), audit),
                             dimension=x.shape[-1], selected=audit['selected'])
        print(name, 'seconds since start', round(perf_counter()-start, 2), flush=True)
        del x
    dump(out/'done.json', dict(part=part, methods=summary, origin=pin, native=native,
                               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    out, root, prep, src, pin, part, *geometry_dirs = sys.argv[1:]
    train(Path(out), Path(root), Path(prep), Path(src), pin, int(part), list(map(Path, geometry_dirs)))
