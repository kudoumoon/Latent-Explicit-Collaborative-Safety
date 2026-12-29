"""B6. Apply B5 and D3 separately to frozen, non-learned background maps."""
from pathlib import Path
import sys
import numpy as np
from wms.safemove import require
from .intake import digest, dump
from .bridge_train import frozen, VOTES, MARGIN, HEADS, TRAIN, read, conditional, offset, train_only
from .pair_run import observation, ledger
from .paired_check import verify
from .background_run import METHODS
from .panels import check
from .ray_extract import _npz, PINS, KEYS
from .loc_metrics import _select
from .vote_audit import read_votes, archive
from .unique import counts

BRIDGE = '85cab39236ba362888043f1e2806750c553b94e1dfb6f15d16f36c67633744c8'


def ranks(folder, pin):
    meta = check(folder, pin)
    require(meta['source'] == PINS['prep1'], 'B6 dispatch')
    return _npz(folder/'rank.npz', meta['scores'], METHODS)


def main(out, ranked, pin, prep, votes, margin, d3, model, rays, *dirs):
    scores = ranks(ranked, pin)
    plans = {k: _select(v)[1] for k, v in scores.items()}
    g, a = frozen(prep, rays, model, dirs)
    parent = check(d3, BRIDGE)
    table = _npz(d3/'roster.npz', parent['roster'], ('groups', 'donors', 'scenes', 'actions'))
    require(np.array_equal(a[TRAIN:], table['actions']), 'D3 order')
    with np.load(d3/'weights.npz', allow_pickle=False) as f:
        require(digest(d3/'weights.npz') == parent['weights'], 'D3 weights')
        old = {h: f['joint_'+h] for h in HEADS}
    y = train_only(margin, a)
    data = check(margin, MARGIN)
    groups = _npz(margin/'audit.npz', data['audit'],
                  ('fold', 'groups', 'logit', 'now', 'y', 'readers'))['groups']
    triads = np.vstack([groups, table['groups']+TRAIN])
    mask = scores['mask']
    require((mask[triads] == mask[triads[:, :1]]).all(), 'matched cameras')
    pins, geo = archive(votes, VOTES), ledger(prep)
    tally = {k: np.empty((321, 34, 54)) for k in METHODS}
    stored = []
    for j, key in enumerate(KEYS):
        record = read_votes(votes, key, pins)
        require(np.array_equal(record['actions'], a[j]), 'B0 order')
        for k in METHODS:
            tally[k][j] = counts(record, plans[k][j])
        if j >= TRAIN:
            obs = observation(prep, geo, key)
            facts = {}
            for k in METHODS:
                idx = plans[k][j].reshape(12, 12)[4:, 0]
                row = verify(idx, **obs)
                for col in ('deeper', 'reads', 'observed', 'anchor_depth', 'indices'):
                    facts[k+'_'+col] = row[col]
            stored.append(facts)
        if (j+1) % 30 == 0:
            print('B6 replay', j+1, flush=True)
    predictions, fits, weights = dict(G=g[TRAIN:]), {}, {}
    for k, x in tally.items():
        for kind in ('joint', 'binary'):
            name = kind+'_'+k
            if kind == 'joint':
                w, audit = conditional.fit(x[:TRAIN], y, g[:TRAIN], groups)
            else:
                valid = y >= 0
                w, audit = offset.fit(x[:TRAIN][valid], y[valid], g[:TRAIN][valid])
            fits[name] = audit
            weights[name] = w
            predictions[name] = g[TRAIN:]+read(x[TRAIN:], w)
        for h, w in old.items():
            predictions[h+'_'+k] = g[TRAIN:]+read(x[TRAIN:], w)
    facts = {k: np.stack([s[k] for s in stored]) for k in stored[0]}
    for name, bank in [('scores', predictions), ('weights', weights), ('pairs', facts), ('x', tally)]:
        with (out/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f, **bank)
    dump(out/'done.json', dict(parent=pin, d3=BRIDGE, votes=VOTES, fit=dump(out/'fit.json', fits),
                               **{k: digest(out/(k+'.npz')) for k in ('scores', 'weights', 'pairs', 'x')}))


if __name__ == '__main__':
    out, folder, pin, *paths = sys.argv[1:]
    main(Path(out), Path(folder), pin, *map(Path, paths))
