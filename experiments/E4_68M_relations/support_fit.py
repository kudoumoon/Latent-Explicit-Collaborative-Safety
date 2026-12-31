"""M19. Fit only the F3 readout. OUT FROZEN STATIC. No access to new targets."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68F_relations.relook import RADIUS
from experiments.E4_68G_relations.feedback import seal
from . import signature_targets, transfer, wide
from .curve_fit import pinned

FROZEN = '8226ef753a8de75a442bdc932466c67faa510b2ba6f788d87140085489ce7037'
ARMS = ('hy', 'geometry', 'shifted')
VARIANTS = ('mass', 'roll', 'count', 'add')
METHODS = (*ARMS, *VARIANTS)
CHOICES = ('select_hy', 'select_geometry')


def movement(delta, valid, shift=False):
    check(delta.shape == (len(valid), 3, valid.shape[1], 3)
          and np.isfinite(delta).all(), 'displacement shape')
    v = delta.astype(float)
    if shift:
        for h, mask in enumerate(valid):
            sites = np.flatnonzero(mask)
            v[h][:, sites] = v[h][:, np.roll(sites, len(sites)//2)]
    length = np.linalg.norm(v, axis=-1).sum(1)
    coherence = np.divide(np.linalg.norm(v.sum(1), axis=-1), length,
                          where=length > 0, out=np.zeros_like(length))
    return np.stack([np.ones_like(length), np.where(valid, length/(3*RADIUS), 0.),
                     np.where(valid, coherence, 0.)], -1)


def pool(p, s, x, union=True):
    check(p.shape == s.shape and p.dtype == s.dtype == bool and p.ndim == 3
          and x.shape[:2] == p.shape[::2] and np.isfinite(x).all() and (x >= 0.).all(),
          'support and site features')
    masks = [p, s]
    if union:
        masks.append(p | s)
    return np.concatenate([m.astype(float) @ x for m in masks], -1)


def inputs(out, fit, static):
    keys = dict(frozen=pinned(out, fit), static=pinned(out, static))
    check(keys['frozen'] == FROZEN and keys['static'] == transfer.PINS['static'], 'inputs')
    for path in (fit, static):
        check(digest(path/'cases.npz') == json.loads((path/'done.json').read_bytes())
              ['files']['cases.npz'], 'case digest')
    with np.load(static/'cases.npz') as original, np.load(fit/'cases.npz') as z:
        code = original['code']
        check(np.array_equal(original['fold'], z['fold'][:39]) and
              np.array_equal(np.bincount(code.flatten()), [981, 249, 54, 42]), 'core')
        ok = z['eligible']
        ids = np.flatnonzero(ok)
        data = {k: z[k][ids] for k in ('valid_site', 'fixed_prob', 'equal__hit',
                                        'equal__available', 'geometry', 'hy', 'equal_surface')}
        check(len(ids) == 162 and ok[:39].all() and
              not data['equal__hit'][~data['equal__available']].any(), 'coverage')
        vals = {name: [] for name in METHODS}
        for seed in transfer.st.SEEDS:
            prior = z[f'source_{seed}'][ids].astype(float)
            for arm in ARMS:
                tag = f'{arm}_{seed}_'
                hit, vote, d = (z[tag+k][ids] for k in ('hit', 'vote', 'delta'))
                q = (prior*vote.mean(1))[..., None]
                valid, face = data['valid_site'], data['equal__hit']
                x = q*movement(d, valid)
                vals[arm].append(pool(hit, face, x))
                if arm == 'hy':
                    vals['mass'].append(pool(hit, face, q))
                    vals['count'].append(pool(hit, face, np.ones_like(q)))
                    vals['roll'].append(pool(hit, face, q*movement(d, valid, True)))
                    vals['add'].append(pool(hit, face, x, False))
    return keys, ids, code, data, {k: np.mean(v, 0) for k, v in vals.items()}


def train(design, code):
    n = len(code)
    use = code % 2 == 0
    group = np.broadcast_to(np.arange(n)[:, None]//3, code.shape)[use]
    count = np.bincount(group)
    check(len(count)*3 == n and (count > 0).all(), 'scene weights')
    w = len(group)/len(count)/count[group]
    x, y = design[:n][use], (code[use] == 2).astype(float)
    rms = np.sqrt(np.average(x*x, weights=w, axis=0))
    keep = rms > 0.
    check(keep.any(), 'no active features')
    scale = np.sqrt(w)
    a = scale[:, None]*x[:, keep]/rms[keep]
    beta, norm = nnls(np.vstack([a, np.eye(a.shape[1])]), np.r_[y*scale, np.zeros(a.shape[1])])
    coeff = np.zeros_like(rms)
    coeff[keep] = beta/rms[keep]
    raw = design @ coeff
    check(np.isfinite(raw).all() and (raw >= 0.).all(), 'non-negative contribution')
    return np.minimum(raw, 1.), dict(coeff=coeff.tolist(), rms=rms.tolist(),
                                    objective=float(norm**2), n=len(group), positive=int(y.sum()))


def main(out, fit, static):
    keys, ids, code, data, features = inputs(out, fit, static)
    f = data['fixed_prob']
    values, params = {}, {}
    for name, x in features.items():
        r, params[name] = train(x, code)
        values[name+'_activity'] = r
        values[name+'_features'] = x
        values[name] = (f+(1.-f)*r >= .5).astype(np.int8)
        check((values[name] >= (f >= .5)).all(), 'fixed protection')
    face = data['equal__available']
    for arm in ('hy', 'geometry'):
        v = np.where(face[:, None], data['equal_surface'], data[arm])
        check((v >= (f >= .5)).all(), 'missing screen')
        values['select_'+arm] = v
    files = {'cases.npz': signature_targets.save(out, 'cases.npz', ids=ids, face=face, **values)}
    seal(out, **keys, data=wide.DATA, group=wide.GROUP, files=files, params=params,
         methods=(*METHODS, *CHOICES), script=digest(Path(__file__)),
         scope='All F3 for readout training. Do not score core or linked assets. '
               'Three blocks P,S,P union S, each with mass, scaled displacement, coherence. '
               'Activity is a clipped least-squares screening score.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
