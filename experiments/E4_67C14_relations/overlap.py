"""C14-H. Retrospective candidate intersections of two sealed proof tables."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C13_applicability.profiles import RUN
from . import free, outcomes as d

RANK = ('H', 'geo', 'shift', 'shuffle')
REF = ('base', 'geo', *d.ARCHIVED)
RISK = ('H', 'shift', 'shuffle', *REF)
LIMITS = (1, 4, 12)


def private(path, meta, fields):
    file = path/'private.npz'
    require(digest(file) == meta['private'], 'private digest')
    with np.load(file, allow_pickle=False) as f:
        return {k: f[k] for k in fields}


def partition(x):
    return x[:, None] == x[None, :]


def align(a, b, forecast):
    ix = a['ix']
    require(ix.shape == (30, 3, 34) and np.array_equal(np.sort(ix.ravel()), np.arange(3060))
            and (ix//34 == ix[:, :, :1]//34).all(), 'candidate permutation')
    history = ix[:, :, 0]//34
    require(np.array_equal(a['unit'][history], np.broadcast_to(
        np.arange(90).reshape(30, 3, 1), ix.shape)), 'history order')
    for key, expected in [('group', np.arange(30)), ('scene', a['scene'])]:
        require(np.array_equal(partition(b[key][history.ravel()]),
                               partition(np.repeat(expected, 3))), key+' partition')
    require(forecast['actions'].shape == (90, 34, 3)
            and np.isfinite(forecast['actions']).all()
            and np.array_equal(forecast['actions'], b['actions'])
            and np.array_equal(a['ids'], forecast['ids'])
            and np.array_equal(a['across'], b['pairs']), 'actions, slate or pairs')
    gate, y, move = a['gate'], a['y'], d.s.LENGTH > 0
    grouped = (move & gate & (y == 1), move & gate & (y == 0), move & gate & (y == 2),
               move & ~gate, np.broadcast_to(~move, ix.shape))
    labels = ('BLOCK', 'FREE', 'CONTACT', 'navigation', 'stop')
    for name, use, size in zip(labels, grouped, d.s.SIZES.values(), strict=True):
        require(use.sum() == size and np.array_equal(b['names'].ravel()[ix] == name, use),
                'labels '+name)
    block = b['names'] == 'BLOCK'
    require(np.array_equal(a['mask__BLOCK'], block)
            and np.array_equal(a['mask__absent'], block & ~b['witness']), 'V3 witness')


def retained(b):
    """OR over addresses, separately for each role and candidate. Keep untested rows."""
    h, tick, member = b['history'], b['tick'], b['member']
    first = b['first']
    require(member.dtype == bool and member.any(1).all()
            and tick.shape == h.shape == (len(member),)
            and ((tick == -1) | ((tick >= 24) & (tick <= 48))).all(), 'membership or write clock')
    require(first.shape == (*member.shape, 2, 2) and ((first >= -1) & (first <= 120)).all()
            and (h >= 0).all() and (h < len(b['kinds'])).all(), 'free cell index')
    valid = member[:, :, None] & (tick >= 0)[:, None, None] & (b['kinds'][h, None] == 1)
    hit = first >= 0
    require(not (hit & ~valid[..., None]).any(), 'ineligible proof')
    roles = np.zeros((len(b['kinds']), member.shape[1], 2, 2), bool)
    np.logical_or.at(roles, h, hit)
    tested = np.zeros(roles.shape[:2], bool)
    np.logical_or.at(tested, h, valid.any(-1))
    return roles.transpose(3, 2, 0, 1), tested


def pair(mask, x, y):
    return dict(both=int((mask & x & y).sum()), left_only=int((mask & x & ~y).sum()),
                right_only=int((mask & ~x & y).sum()), neither=int((mask & ~x & ~y).sum()))


def alarms(mask, alarm):
    return dict(n=int(mask.sum()), counts={k: int((mask & v).sum()) for k, v in alarm.items()},
                H_vs={k: pair(mask, alarm['H'], v) for k, v in alarm.items() if k != 'H'})


def describe(mask, surface, slate, moving, fixed, tested, first, alarm):
    has, full = moving.any(0), surface.any(0)
    same = (moving & surface).any(0)
    code = free.transition(np.stack((fixed.any(0), has), axis=-1))
    motion = mask & has

    def count(m):
        return int((mask & m).sum())

    def event(m):
        return dict(**pair(mask, has, m), same_role=count(m & same),
                    different_only=count(m & has & full & ~same))

    location = {}
    for name, rank in first.items():
        location[name] = {}
        for k in LIMITS:
            hit = (rank > 0) & (rank <= k)
            location[name][str(k)] = dict(**event(hit),
                                          vs_alarm=pair(motion, hit, alarm[name]),
                                          H_vs_method=pair(motion, (first['H'] > 0)
                                                           & (first['H'] <= k), hit))
    role = {key: count(m) for key, m in {
        'primary_only': moving[0] & ~moving[1], 'secondary_only': moving[1] & ~moving[0],
        'both': moving.all(0), 'same_primary': moving[0] & surface[0],
        'same_secondary': moving[1] & surface[1]}.items()}
    groups = dict(all=mask, scheduled=motion, without_scheduled=mask & ~has,
                  scheduled_surface=motion & full, scheduled_no_surface=motion & ~full,
                  scheduled_proposed=motion & slate, scheduled_same_role=motion & same)
    return dict(n=int(mask.sum()), tested=count(tested), untested=count(~tested),
                scheduled=count(has), roles=role, surface=event(full), proposed=event(slate),
                transition={k: count(tested & (code == j)) for j, k in enumerate(free.CHANGE)},
                location=location, alarms={k: alarms(v, alarm) for k, v in groups.items()})


def main(out, scoring, pin, cells, cell_pin, forecast):
    dm, em = check(scoring, pin), check(cells, cell_pin)
    fm = check(forecast, dm['forecast'])
    require(dm['clock'] == d.s.CLOCK and dm['target'] == fm['targets'] == d.transport.A
            and dm['fit'] == d.B2 and dm['table'] == d.s.EVAL and em['parents'] == [
                free.PINS['prep1'], free.A0, free.A1, free.SOURCE, d.s.CLOCK, RUN], 'parents')
    x = _npz(forecast/'scores.npz', fm['data'], ('ids', 'actions', 'rank', 'risk'))
    fields = ['ids', 'unit', 'scene', 'ix', 'y', 'gate', 'across', 'roles', 'proof',
              'mask__BLOCK', 'mask__absent', 'mask__available', 'mask__proposed']
    a = private(scoring, dm, fields+['first__'+k for k in RANK]+['logit__'+k for k in RISK])
    b = private(cells, em, ('history', 'member', 'tick', 'first', 'kinds', 'actions', 'group',
                            'scene', 'names', 'pairs', 'witness', 'rigid_crossing'))
    align(a, b, x)
    (fixed, moving), tested = retained(b)
    block, absent = a['mask__BLOCK'], a['mask__absent']
    surface, slate = a['roles'], a['proof'].any(-1)
    require(surface.shape == (2, 90, 34) and not surface.all(0).any()
            and not (slate & ~surface.any(0)).any()
            and np.array_equal(block & slate, a['mask__proposed'])
            and np.array_equal(block & surface.any(0), a['mask__available'])
            and not (moving.any(0) & ~b['rigid_crossing']).any(), 'proof alignment')
    first, alarm = {}, {}
    for k in RANK:
        first[k] = d.first_hit(x['rank'][fm['rank_names'].index(k)], a['proof'])
        require(np.array_equal(first[k], a['first__'+k])
                and np.array_equal((first[k] > 0) & (first[k] <= 144), slate), 'rank replay '+k)
    for k in RISK:
        z = a['logit__'+k]
        require(z.shape == block.shape and np.isfinite(z).all(), 'risk '+k)
        if k not in d.ARCHIVED:
            require(np.array_equal(z, x['risk'][fm['risk_names'].index(k)]), 'logit replay '+k)
        alarm[k] = z >= 0
    masks = dict(BLOCK=block, BLOCK_missing=absent, BLOCK_witness=block & ~absent)
    summary = {k: describe(m, surface, slate, moving, fixed, tested, first, alarm)
               for k, m in masks.items()}
    summary.update({k: alarms(b['names'] == k, alarm) for k in ('FREE', 'CONTACT', 'navigation', 'stop')})
    require([(t['n'], t['scheduled']) for t in (summary[k] for k in masks)]
            == [(228, 54), (86, 30), (142, 24)] and (absent & surface.any(0)).sum() == 46
            and (block & surface.any(0)).sum() == 130 and (block & slate).sum() == 91
            and (absent & slate).sum() == 34 and (absent & tested).sum() == 74, 'archived totals')
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, fixed=fixed, moving=moving, tested=tested, surface=surface,
                            slate=slate, names=b['names'], witness=b['witness'],
                            **{'first__'+k: v for k, v in first.items()},
                            **{'alarm__'+k: v for k, v in alarm.items()})
    dump(out/'done.json', dict(scoring=pin, free=cell_pin, forecast=dm['forecast'],
                               private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*(v if i in (2, 4) else Path(v) for i, v in enumerate(sys.argv[1:])))
