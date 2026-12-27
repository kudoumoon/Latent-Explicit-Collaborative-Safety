"""C14-F. Blind substitutions in the fixed H readout. No development references."""
import io
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from experiments.E4_67C13_applicability import likelihood as ll
from . import transport as tr, link
from .contribution import B1

NAMES = ('H', 'shift', 'shuffle', 'geo', 'shift_motion', 'shift_proxy')
N = tr.TRAIN
FIELDS = ('ids', 'valid', 'xyz', 'actions', 'original', 'ranks', 'base',
          'w', 'mu', 'varying', 'scale', 'motion')


def coefficients(folder, meta):
    with np.load(io.BytesIO(_checked(folder/'weights.npz', meta['weights'])),
                 allow_pickle=False) as f:
        return {k: f[k] for k in f if k.startswith('H_-1') or k in ('scale_H', 'risk_H')}


def apply(block, rel, weights):
    outputs = []
    for task in ('motion', 'proxy'):
        def value(k):
            return weights['H_-1_'+task+'_'+k]
        common, visual = value('common'), value('H')
        z = np.concatenate(((block-common[:-1])/common[-1],
                            (rel-visual[:-1])/visual[-1]), axis=-1)
        outputs.append(z @ value('coef') + value('centre'))
    return np.concatenate(outputs, axis=-1)


def subset(r, scores, indices):
    require(scores.shape == (len(indices), 144), 'pair size')
    block = link.pool(scores[:, None], r['valid'][indices//34])[:, 0]
    scaled = (block-r['mu'])*r['varying']/r['scale']
    design = np.column_stack((r['base'].reshape(3060, -1)[indices], scaled))
    return ll.accumulate(design[:, None], r['w'][1:], r['w'][0])[:, 0]


def risk(r, scores):
    require(scores.shape == (90, 34, 144), 'intervention size')
    return subset(r, scores.reshape(-1, 144), np.arange(3060)).reshape(90, 34)


def read(folder, pin):
    ref = check(folder, pin)
    require(ref['names'] == list(NAMES), 'replay order')
    r = _npz(folder/'replay.npz', ref['data'], FIELDS)
    r['ranks'] = dict(zip(NAMES, r['ranks']))
    r['risk'] = lambda scores: risk(r, scores)
    r['subset'] = lambda scores, indices: subset(r, scores, indices)
    require(np.array_equal(r['risk'](r['ranks']['H']), r['original']), 'replay')
    return r


def main(out, forecast, pin, prediction, bank, margin, old, prep, rays, bridge, model, *dirs):
    dm = check(forecast, pin)
    cm = check(prediction, dm['fit'])
    require(cm['train'] == dm['targets'] == tr.A and cm['folds'] == dm['margin'] == tr.MARGIN,
            'upstream')
    cw, w = coefficients(prediction, cm), coefficients(forecast, dm)
    z = _npz(prediction/'pred.npz', cm['pred'], tr.a.METHODS)['H'][N:]
    dx = _npz(forecast/'scores.npz', dm['data'], ('ids', 'actions', 'rank', 'risk'))
    train = _npz(forecast/'training.npz', dm['training'], dm['rank_names'])['H']
    term = _npz(forecast/'terms.npz', dm['terms'], link.MECHANISMS)['H']
    x = tr.read_bank(bank, cm['bank'])
    raw, a, y, _, _, _ = ll.get_blocks(old, B1, prep, rays, margin, bridge, model, dirs)
    require(np.array_equal(a, x['actions']) and np.array_equal(dx['actions'], a[N:])
            and np.array_equal(dx['ids'], x['id'][N:]), 'D register')
    base = np.concatenate([ll.transform(raw[k], y)[0][N:]
                           for k in dict(ll.variants())['motion']], -1)
    train_valid = x['valid'][:N]
    x = {k: v[N:] for k, v in x.items()}
    design = tr.blocks(x)
    versions = {k: apply(design['common'], design[k], cw) for k in NAMES[:4]}
    versions['shift_motion'] = np.concatenate([versions['shift'][..., :10], z[..., 10:]], -1)
    versions['shift_proxy'] = np.concatenate([z[..., :10], versions['shift'][..., 10:]], -1)
    require(np.array_equal(versions['H'], z), 'motion and proxy replay')
    scores = {}
    for name, path in versions.items():
        beta = w['H_-1']
        scores[name] = np.stack([beta[0]+link.features(x, i, 'H', p) @ beta[1:]
                                 for i, p in enumerate(path)])
    require(np.array_equal(np.where(x['valid'][:, None], scores['H'], -1.e10),
                           dx['rank'][dm['rank_names'].index('H')]), 'rank replay')
    labels = link.pool(train, train_valid)
    encoded = labels[y >= 0]
    mu = encoded.mean(0)
    varying = np.ptp(encoded, axis=0) > 0
    scale = np.sqrt(np.mean(np.sum((encoded[:, varying]-mu[varying])**2, axis=1)))
    require(np.array_equal(w['scale_H'], np.stack([mu, varying/scale])), 'pool training scale')
    expected = dx['risk'][dm['risk_names'].index('H')]
    r = dict(ids=dx['ids'], valid=x['valid'], xyz=x['xyz'], actions=a[N:], original=expected,
             base=base, w=w['risk_H'], mu=mu, varying=varying, scale=scale,
             ranks=np.stack(list(scores.values())), motion=np.stack(list(versions.values())))
    direct = (link.pool(scores['H'], x['valid'])-mu)*varying/scale
    require(np.array_equal(risk(r, scores['H']), expected) and
            np.array_equal(ll.accumulate(direct, r['w'][-8:], 0.), term), 'action replay')
    with (out/'replay.npz').open('xb') as f:
        np.savez(f, **r)
    dump(out/'done.json', dict(forecast=pin, names=NAMES, data=digest(out/'replay.npz')))


if __name__ == '__main__':
    main(*(v if i == 2 else Path(v) for i, v in enumerate(sys.argv[1:])))
