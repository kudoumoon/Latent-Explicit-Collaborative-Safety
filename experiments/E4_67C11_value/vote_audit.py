"""B0 independent evaluation. Compare all addresses against C10-D before scoring."""
from pathlib import Path
import json
import sys

import numpy as np

from experiments.E4_67C9_motion.metrics import PAIRS, LENGTH, _rectangles
from experiments.E4_67C9_motion.score import dispatch
from experiments.E4_67C10_evidence.write_eval import frozen, registered, records
from experiments.E4_67C10_evidence.separability import read
from wms.safemove import require
from wms.smb import Development
from .motion_votes import COUNT, STATIC, DEEPER
from .intake import digest, dump
from .ray_extract import PINS, KEYS, _npz
from .vote_export import decode


def archive(folder, pin):
    require(digest(folder/'done.json') == pin and (folder/'exit').read_text().strip() == '0',
            'B0 archive receipt')
    meta = json.loads((folder/'done.json').read_bytes())
    require(set(meta['records']) == set(KEYS) and meta['source'] == PINS['prep1'], 'coverage')
    return meta['records']


def read_votes(folder, key, pins):
    return _npz(folder/(key+'.npz'), pins[key], ('state', 'valid', 'xyz', 'actions', 'hit', 'supported'))


def types(data, idx):
    masks = decode(data, idx)
    hit = masks['hit']
    both = masks['supported']
    changed = data['state'][idx, STATIC] == DEEPER
    require(not (both & ~hit).any(), 'invalid support')
    moving = np.arange(9) != STATIC
    dynamic = both[:, :, moving].any(-1)
    return dict(static=both[..., STATIC], moving=hit[:, :, moving].any(-1),
                matched=dynamic, changed_match=dynamic & changed,
                legacy=hit[..., STATIC] & changed)


def supported(block, free):
    return dict(n=int(block.size), only_block=int((block & ~free).sum()),
                only_free=int((free & ~block).sum()), both=int((free & block).sum()),
                neither=int((~free & ~block).sum()))


def outcomes(x, y, gate, scenes):
    b = gate & (y == 1) & (LENGTH > 0)
    f = gate & (y == 0) & (LENGTH > 0)
    valid = {'BLOCK': b, 'FREE': f, 'CONTACT': y == 2, 'nav': ~gate,
             'stop': np.broadcast_to(LENGTH == 0, y.shape)}
    require(np.all(sum(v.astype(int) for v in valid.values()) == 1), 'disjoint strata')
    yes = x > 0
    require(not yes[..., 1].any(), 'stop vote')
    groups = {}
    for name, mask in valid.items():
        means = [float(yes[mask & (scenes == s)[:, None, None]].mean())
                 for s in np.unique(scenes) if mask[scenes == s].any()]
        groups[name] = dict(n=int(mask.sum()), hits=int(yes[mask].sum()), points=int(x[mask].sum()),
                            scenes=len(means), scene_hit_rate=float(np.mean(means)) if means else None)
        groups[name]['scene_counts'] = [[int(m.sum()), int(yes[m].sum()), int(x[m].sum())]
                                        for s in np.unique(scenes)
                                        for m in [mask & (scenes == s)[:, None, None]]]
    equal = LENGTH[:, None] == LENGTH
    g, i, a, c = np.nonzero(b[..., :, None] & f[..., None, :] & equal)
    within = supported(yes[g, i, a], yes[g, i, c])
    u, v = PAIRS.T
    cross = (b[:, u] & f[:, v]) | (b[:, v] & f[:, u])
    block = np.where(b[:, u], yes[:, u], yes[:, v])
    free = np.where(b[:, u], yes[:, v], yes[:, u])
    paired = supported(block[cross], free[cross])
    rect = next(r for name, r, _ in _rectangles(y, gate) if name == 'main')
    g, _, i, j, a, c = rect
    require(len(g) == 415, 'C9 main')
    delta = (yes[g, i, a].astype(int)-yes[g, j, a])-(yes[g, i, c].astype(int)-yes[g, j, c])
    main = dict(n=len(g), right=int((delta > 0).sum()), wrong=int((delta < 0).sum()),
                tied=int((delta == 0).sum()))
    return dict(groups=groups, by_action=within, by_history=paired, interaction=main)


def main(out, root, prep, votes, pin, writer, parts):
    require(digest(prep/'done.json') == PINS['prep1'] and digest(prep/'private.json') ==
            json.loads((prep/'done.json').read_bytes())['mapping'], 'C9 dispatch')
    ledger = archive(votes, pin)
    pins = [registered(p, 'D', f'cx27part{i}') for i, p in enumerate(parts)]
    wp = registered(writer, 'K', 'cx27write3')
    proposed = frozen(writer, pins)
    pools = {k[:-4]: v for k, v in proposed.items() if k.endswith('_one')}
    require(len(pools) == 15, 'C10-K roster')
    rows = records(parts)
    predictions = {}
    for h, key in enumerate(KEYS[231:]):
        data = read_votes(votes, key, ledger)
        require(np.array_equal(read(rows[key], key, 'blind')['actions_m'], data['actions']),
                'C10-D candidate mapping')
        old = read(rows[key], key, 'targets')['one'].reshape(34, COUNT) > 0
        full = types(data, slice(None))
        diff = np.argwhere(old != full['legacy'])
        if len(diff):
            dump(out/'conflict.json', dict(index=key, locations=diff.tolist()))
            raise ValueError('C10-D grid mismatch')
        for name in ['full', *pools]:
            masks = full if name == 'full' else types(data, pools[name][h])
            for criterion, mask in masks.items():
                if name != 'full':
                    require(np.array_equal(mask, full[criterion][:, pools[name][h]]),
                            'address selection')
                predictions.setdefault(name+'__'+criterion, []).append(mask.sum(1))
    with (out/'counts.npz').open('xb') as f:
        np.savez(f, **predictions)
    archive_sha = digest(out/'counts.npz')
    ix, y, gate, scenes = dispatch(Development(root, split='dev'), prep)
    summary = {}
    for k, v in predictions.items():
        summary[k] = outcomes(np.array(v).ravel()[ix], y, gate, np.array(scenes))
    require(summary['full__legacy']['groups']['BLOCK']['hits']
            + sum(r['hits'] for g, r in summary['full__legacy']['groups'].items()
                  if g != 'BLOCK') == 318, 'C10-D one availability')
    dump(out/'done.json', dict(votes=pin, write=wp, parts=pins, counts=archive_sha,
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    out, root, prep, votes, pin, writer, *parts = sys.argv[1:]
    main(Path(out), Path(root), Path(prep), Path(votes), pin, Path(writer), list(map(Path, parts)))
