"""C13-I. Intersection of the frozen matched-history and nomination audits."""
from pathlib import Path
import sys
import numpy as np

from .history_score import CLOCK, D3, check, digest, dump, require, _npz, metrics
from .interleave import RESULT, compare

MIX = '504dcf2a56c09d423517dd07322e71e670f612756a9e251bbeb57f8bbfd5d49b'


def panel(rows, common, names, unit, absent):
    width = names.shape[1]
    left, right = rows.T
    require((names.ravel()[rows] == ['BLOCK', 'FREE']).all()
            and (left % width == right % width).all()
            and (unit.ravel()[left]//3 == unit.ravel()[right]//3).all()
            and np.array_equal(common[:, 0] == 0, absent.ravel()[left]), 'pairs')
    unique = np.zeros_like(absent, dtype=bool)
    unique.flat[left] = True
    return unique


def methods():
    seeds = ('H_1051', 'H_2027')
    singles = [k+h for h in seeds for k in ('', 'peer1_', 'peer2_')]
    pairs = [seeds, ('near', 'reveal')]
    pairs.extend((h, 'near_reveal') for h in singles)
    mixed = [k for a, b in pairs for k in [a+'__'+b, b+'__'+a]]
    return ['grid', 'near', 'reveal', 'near_reveal']+singles+mixed


def evaluate(hit, roles, unique, block, absent, rigid, unit, scene):
    require(not (roles[:, 0] & roles[:, 1] & block).any()
            and not (unique & roles[:, 1]).any()
            and np.array_equal(roles.any(1), hit['grid'])
            and not (hit['grid'] & block & ~rigid).any(), 'actor partition')
    require(all(v.dtype == bool and not (v & ~hit['grid']).any()
                for v in hit.values()), 'grid bound')
    result = {}
    for key, mask in [('all', block), ('all_missing', absent),
                      ('matched', unique), ('matched_missing', unique & absent)]:
        row = dict(rigid=int((mask & rigid).sum()), coverage={})
        for k, v in hit.items():
            stats = metrics(v, mask, unit, scene)
            stats['roles'] = [int((v & mask & a).sum()) for a in roles.transpose(1, 0, 2)]
            row['coverage'][k] = stats
        if key.startswith('matched'):
            row['vs'] = {
                k: {j: compare(v, z, mask, unit, scene) for j, z in hit.items() if j != k}
                for k, v in hit.items() if k in ('H_1051', 'H_2027') or
                k in ('H_1051__near_reveal', 'H_2027__near_reveal',
                      'near_reveal__H_1051', 'near_reveal__H_2027')}
        result[key] = row
    return result


def main(out, clock, archive, parent, mixture, bridge):
    p, m = check(parent, RESULT), check(mixture, MIX)
    require(m['parent'] == RESULT and p['A'] == CLOCK and p['bridge'] == D3
            and digest(mixture/'private.npz') == m['private']
            and digest(parent/'coverage.npz') == p['coverage'], 'receipts')
    a = _npz(clock/'pairs.npz', check(clock, CLOCK)['pairs'], ('rows', 'common', 'names'))
    roster = _npz(bridge/'roster.npz', check(bridge, D3)['roster'],
                  ('actions', 'scenes', 'groups', 'donors'))
    g = roster['groups']
    scene = roster['scenes'][g[:, 0]]
    require(np.array_equal(np.sort(g.ravel()), np.arange(90))
            and (roster['scenes'][g] == scene[:, None]).all(), 'order')
    units = np.empty(90, int)
    units[g] = np.arange(90).reshape(30, 3)
    unit = np.broadcast_to(units[:, None], (90, 34))
    data = _npz(archive/'registered.npz', check(archive, p['archive'])['data'],
                ('mask', 'valid', 'distance'))
    proof = np.unpackbits(data['mask'], axis=-1).astype(bool)
    results = {}
    with np.load(parent/'coverage.npz', allow_pickle=False) as c, np.load(
            mixture/'private.npz', allow_pickle=False) as h:
        block, absent = c['BLOCK'], c['absent']
        unique = panel(a['rows'], a['common'], a['names'], unit, absent)
        require(len(a['rows']) == 180 and unique.sum() == 111 and absent.sum() == 86
                and np.array_equal(block, a['names'] == 'BLOCK')
                and not (absent & ~block).any(), 'scope')
        for mode in ('certificate', 'nearby'):
            roles = proof if mode == 'certificate' else proof & (data['distance'][:, :, None] <= .01)
            hit = {k: (h if '__' in k else c)[mode+'_'+k] for k in methods()}
            results[mode] = evaluate(hit, roles.any(-1), unique, block, absent, c['rigid'],
                                     unit, scene)
    dump(out/'done.json', dict(clock=CLOCK, parent=RESULT, mixture=MIX, bridge=D3,
                               summary=dump(out/'summary.json', results)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
