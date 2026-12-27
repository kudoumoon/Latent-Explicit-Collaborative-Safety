"""C11-D3. Freeze D2, estimate the extra contribution of B4-selected depth."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.design import actions
from wms.safemove import require
from . import offset, conditional
from .foreground_score import read_blind, B3
from .intake import dump, digest
from .loc_metrics import _select
from .motion_votes import CELLS, COLS, ROWS, COUNT
from .pair_run import B4
from .panels import check, registration, SOURCE
from .ray_extract import _npz
from .risk_dot import accumulate
from .risk_train import design, geometry, read_rays
from .screen import shifted
from .unique import counts
from .value_predict import MARGIN, VOTES, train_only, TRAIN
from .vote_audit import archive, read_votes

D0 = '257fa682853f1fa057f723c3f7c46f539e5e58c73c4bb6ba57d1ee39d5f25ffe'
D2 = '9089786139e732b8bda84e9723e0ad11922b65f52820e49667478d52c24c2429'
HEADS = ('H_1051', 'H_2027')


def frozen(prep, rays, model, dirs):
    g = geometry(prep, dirs)
    r = read_rays(rays, D0)
    require(np.array_equal(g['actions'], r['actions']), 'D3 geometry alignment')
    m = check(model, D2)
    require(m['native'] and m['origin'] == D0, 'D2 geometry')
    a = _npz(model/'G.npz', m['methods']['G']['scores'],
             ('absolute', 'absolute_weight', 'relative', 'relative_weight'))
    w = a['absolute_weight']
    x = design('G', g, r)[0]
    z = accumulate(x, w[1:], w[0])
    require(z[TRAIN:].tobytes() == a['absolute'].tobytes(), 'frozen score mismatch')
    return z, g['actions']


def proposals(writer, screen):
    scores = read_blind(writer, B4, screen)
    weights = check(writer, B4)
    plans = _npz(writer/'plans.npz', weights['plans'], set(scores)-{'prior', 'fixed'})
    for k in ('prior', 'fixed'):
        plans[k] = np.broadcast_to(_select(scores[k][:1])[1], (321, 144))
    return plans


def address(plan, a):
    n = len(a)
    p = np.asarray(plan, dtype=np.int64).reshape(n, 12, 12)
    require(np.array_equal(p//CELLS, np.broadcast_to(np.arange(12)[:, None], p.shape)), 'slot')
    xy = np.stack(np.divmod(p % CELLS, COLS), -1).mean(2)/[ROWS-1, COLS-1] - .5
    gate = actions(a.astype(np.float64))[1]
    return (xy.reshape(n, 1, 24, 1)*gate[..., None, :]).reshape(n, 34, 96)


def bank(votes, plans, a, donors):
    pins = archive(votes, VOTES)
    own = {k: np.empty((321, 34, 54)) for k in [*plans, 'full']}
    swapped = {(k, j): np.empty((90, 34, 54)) for k in HEADS for j in (1, 2)}
    for i in range(321):
        data = read_votes(votes, f'{i:03d}', pins)
        require(np.array_equal(data['actions'], a[i]), 'vote alignment')
        own['full'][i] = counts(data, np.arange(COUNT))
        for k, idx in plans.items():
            own[k][i] = counts(data, idx[i])
            require((own[k][i] <= own['full'][i]).all(), 'subset')
        if i >= TRAIN:
            for (k, j), cube in swapped.items():
                cube[i-TRAIN] = counts(data, plans[k][TRAIN+donors[j-1, i-TRAIN]])
        if (i+1) % 30 == 0:
            print('tallied', i+1, flush=True)
    for k in HEADS:
        own['address_'+k] = address(plans[k], a)
        volume = own[k][..., ::2].sum(-1, keepdims=True)
        own['total_'+k] = volume
        own['any_'+k] = (volume > 0).astype(float)
    return own, swapped


def variants(x, swapped, donors, k, n):
    for j, peer in enumerate(donors, 1):
        require(np.array_equal(donors[2-j, peer], np.arange(len(peer))), 'inverse shift')
        yield f's{j}', swapped[k, j]
        yield f'd{j}', swapped[k, 3-j][peer]
        yield f'b{j}', x[n:][peer]


def read(x, beta):
    z = accumulate(x, beta, 0.)
    require(z.tobytes() == accumulate(x[:, ::-1], beta, 0.)[:, ::-1].tobytes()
            and not z[~x.any(-1)].any(), 'unsupported or order-dependent increment')
    return z


def main(out, prep, rays, model, margin, writer, screen, votes, base, source, *dirs):
    g, a = frozen(prep, rays, model, dirs)
    y = train_only(margin, a)
    meta = check(margin, MARGIN)
    groups = _npz(margin/'audit.npz', meta['audit'],
                  ('fold', 'groups', 'logit', 'now', 'y', 'readers'))['groups']
    require((a[groups] == a[groups[:, :1]]).all(), 'train alignment')
    plans = proposals(writer, screen)
    views, dev_groups, scenes = registration(prep, base, source)
    require(np.array_equal(a[TRAIN:], np.stack([v['actions'] for _, _, v in views])), 'E0 order')
    donors = np.stack([shifted(np.arange(90), dev_groups, j) for j in (1, 2)])
    own, swapped = bank(votes, plans, a, donors)
    require(len(own) == 23, 'D3 coverage')
    fits, weights, deltas = {}, {}, {}
    for key, x in own.items():
        train = x[:TRAIN]
        for spec in ('joint', 'binary'):
            name = spec+'_'+key
            if spec == 'joint':
                w, stats = conditional.fit(train, y, g[:TRAIN], groups)
            else:
                valid = y >= 0
                w, stats = offset.fit(train[valid], y[valid], g[:TRAIN][valid])
            weights[name] = w
            fits[name] = stats
            deltas[name] = read(x[TRAIN:], w)
            if key in HEADS:
                for tag, t in variants(x, swapped, donors, key, TRAIN):
                    inc = read(t, w)
                    if tag.startswith('b'):
                        require(np.array_equal(inc, deltas[name][donors[int(tag[1])-1]]), 'double swap')
                    deltas[name+'_'+tag] = inc
    require(len(deltas) == 70, 'D3 ablations')
    for file, data in [('scores', dict(G=g[TRAIN:], **deltas)), ('weights', weights),
                       ('design', {k: v[TRAIN:] for k, v in own.items()}),
                       ('roster', dict(groups=dev_groups, donors=donors, scenes=scenes, actions=a[TRAIN:]))]:
        with (out/(file+'.npz')).open('xb') as f:
            np.savez_compressed(f, **data)
    dump(out/'done.json', dict(model=D2, rays=D0, writer=B4, screen=B3, votes=VOTES, margin=MARGIN,
                               source=SOURCE, designs=sorted(own), names=sorted(deltas),
                               stats=dump(out/'fits.json', fits),
                               **{k: digest(out/(k+'.npz')) for k in ('scores', 'weights', 'design', 'roster')}))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
