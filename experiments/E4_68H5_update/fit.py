"""Fit only on sibling-complete training groups. Transfer offsets after fitting."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.closest import geometry
from experiments.E4_68F_relations.learn import fold_ids
from experiments.E4_68G_relations.surface_risk import G4, TARGETS
from experiments.E4_68H_relations.ledger import purchases
from .observe import BANK, PUBLIC, TILES, digest, f, seal, write
from .motion import compile_bank, sigmoid, solve


def binary(book):
    flags = [book[k] for k in ('hit', 'refute', 'unknown', 'fresh_old')]
    flags.append(book['drop'].any(-1))
    return np.concatenate([flag.any(2) for flag in flags], -1).astype(float)


def data_for_fit(public, observed, tiles):
    receipt = json.loads((observed/'done.json').read_bytes())
    f.check(digest(public) == receipt['public'] == PUBLIC
            and digest(tiles/'done.json') == TILES
            and digest(tiles/'geometry.npz') == receipt['bank'] == BANK
            and digest(observed/'observed.npz') == receipt['observations']
            and receipt['calls'] == 156 and receipt['cost'] == 66924, 'inputs')
    book = purchases(tiles, 'geometry')
    with np.load(public) as data, np.load(observed/'observed.npz') as sample:
        centers = data['z'][:, f.FRAMES].reshape(39, 3, -1)
        raw, ids = sample['raw'], sample['ids']
        f.check(raw.shape == (39, 3, 4, 144) and np.array_equal(ids, book['ids'])
                and np.array_equal(np.take_along_axis(centers, ids[:, None, :], 2),
                                   raw[..., 78]), 'centre alignment')
        offset = geometry(data['z'], data['valid'], data['k'], data['action'])
        bank, peak = compile_bank(centers, raw, ids, data['k'], data['action'])
    return bank, peak, offset, binary(book)


def learn(bank, offset, bits, labels):
    c, p = bank['center'], bank['measured']
    both = np.concatenate([c, p], axis=-1)
    arms = dict(full=both, free=c, unpaired=both, flags=np.concatenate([c, bits], -1))
    delta, fits = {}, []
    count = np.zeros(len(c), int)
    for fold in range(4):
        train, test = fold_ids(fold)
        f.check(np.array_equal(test, np.where(np.arange(39)//3 % 4 == fold)[0])
                and not np.intersect1d(train//3, test//3).size
                and len(np.union1d(train, test)) == 39, 'parent partition')
        count[test] += 1
        for name, x in arms.items():
            beta, trace = solve(x[train], offset[train], labels[train], name != 'unpaired')
            fits.append(dict(fold=fold, name=name, coefficients=beta.tolist(), trace=trace,
                             train=(train[::3]//3).tolist(), test=(test[::3]//3).tolist()))
            if name == 'full':
                before = c[test] @ beta[:8]
                values = {'before': before}
                for key, features in bank.items():
                    if key != 'center':
                        values[key] = before + features[test] @ beta[8:]
            else:
                values = {name: x[test] @ beta}
            for key, v in values.items():
                if key not in delta:
                    delta[key] = np.full_like(offset, np.nan)
                delta[key][test] = v
    f.check((count == 1).all() and all(np.isfinite(v).all() for v in delta.values()),
            'prediction coverage')
    return delta, fits


def transfer(prior, change):
    f.check(((prior > 0.) & (prior < 1.)).all(), 'unbounded prior')
    p = sigmoid(np.log(prior) - np.log1p(-prior) + change)
    return np.where(change == 0., prior, p)


def main(out, public, target, observed, tiles, mapped):
    f.check(digest(target) == TARGETS, 'training targets')
    bank, peak, offset, bits = data_for_fit(public, observed, tiles)
    with np.load(target) as data:
        delta, fits = learn(bank, offset, bits, data['y'])
    # No G4 outputs were inputs to a fit, even as offsets.
    f.check(digest(mapped/'learned.npz') == G4, 'frozen warning model')
    with np.load(mapped/'learned.npz') as frozen:
        prior = frozen['risk'].astype(float)
    pred = {k: transfer(prior, v) for k, v in delta.items()}
    pred['g4'] = prior
    pred['static'] = sigmoid(offset)
    for key in ('before', 'measured', 'free'):
        pred['static_'+key] = sigmoid(offset + delta[key])
    raw = write(out, 'features.npz', **bank, peak=peak, offset=offset, bits=bits)
    pin = write(out, 'pred.npz', **pred)
    with (out/'fits.json').open('x') as log:
        json.dump(fits, log, indent=2, allow_nan=False)
    seal(out, public=PUBLIC, target=TARGETS, g4=G4, observations=digest(observed/'done.json'),
         tiles=TILES, features=raw, predictions=pin, fits=digest(out/'fits.json'),
         models=len(fits), arms=list(pred), scope='pre-departure candidate warnings only')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
