"""C16-H. Do simple RGB differences suffice without trajectory-guided selection?"""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C4_safety.witness import read_tile
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C11_value.panels import check
from . import controlled as d, exchange as f

TRANSFER = 'c5498b5e12dea22d5f6155c07adc99f69b6f4524bd80ed30dce87e08841eb2e8'
SCHEMES = ('global', 'union', 'wide', 'complete')


def delta(images):
    require(images.shape == (2, 480, 832, 3) and images.dtype == np.uint8, 'raw RGB')
    return np.abs(images[1].astype(float)-images[0]).sum(-1).reshape(
        15, 32, 26, 32).mean((1, 3)).ravel()


def peak(scores, cells):
    cells = np.unique(cells)
    values = scores[cells]
    idx = values.argmax()
    return int(cells[idx]), int((values == values[idx]).sum()), float(values[idx])


def plan(panel, a):
    picks, ties, maxima = [], [], []
    for i, side in enumerate(a['side']):
        cam = panel.numeric(f'numeric/{i:03d}.npz', ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        require(np.array_equal(cam['camera_cv'][4], cam['camera_cv'][8])
                and np.array_equal(cam['camera_cv'][8], a['pose'][i]), 'pose')
        scores = delta(cam['rgb'][[4, 8]])
        # Compute the unconditional choice before applying either mask.
        independent = peak(scores, np.arange(390))
        ids = a['ids'][i]
        require(np.unique(ids).size == 18 and np.array_equal(scores[ids], a['scores'][i, :, 0]),
                'F raw RGB scores')
        selection = [independent, peak(scores, ids), peak(scores, ids[side])]
        passed = a['base'][i, side] == 'PASS'
        support = a['coarse'][i, side, 0][:, passed]
        freq = (support > 0).sum(-1)
        order = np.lexsort((ids[side], d.DX**2+d.DY**2, -scores[ids[side]],
                            -support.sum(-1), -freq))
        full = ids[side, order[0]]
        require(full == a['picks'][i, 0, f.METHODS.index('rgb_delta')], 'F address')
        picks.append([x[0] for x in selection]+[full])
        ties.append([x[1] for x in selection])
        maxima.append([x[2] for x in selection])
    return dict(picks=np.array(picks), ties=np.array(ties), maxima=np.array(maxima))


def reply(panel, a, chosen):
    result = np.empty((d.N, len(SCHEMES), 2, 3), int)
    for i, loc in enumerate(chosen):
        image = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
        require(image.shape == (480, 832), 'verification frame')
        for j, pos in enumerate(loc):
            y, x = divmod(int(pos), 26)
            tile = image[32*y:32*y+32, 32*x:32*x+32]
            require(np.isfinite(tile).all() and tile.min() > 0, 'depth')
            for s in range(2):
                test = read_tile(image, pos, a['pose'][i], a['axes'][i, s])
                result[i, j, s] = test['count']
    checked = result > 0
    wide = a['side'][:, None, None, None] == np.arange(2)[None, None, :, None]
    return dict(count=result, both=np.where(checked, 'REJECT', a['base'][:, None]),
                restricted=np.where(checked & wide, 'REJECT', a['base'][:, None]))


def score(a, plan, r, y, bank):
    truth, group, base = y['truth'], y['group'], a['base']
    require((truth == 'PENETRATION').sum() == 396, 'C5 coverage')
    result = {}
    whole = r['both'][:, -1]
    for i, name in enumerate(SCHEMES):
        mask = a['ids'] == plan['picks'][:, i, None, None]
        table = dict(in_union=int(mask.any((1, 2)).sum()),
                     in_wide=int(mask[np.arange(d.N), a['side']].any(1).sum()),
                     modified=int((plan['picks'][:, i] != plan['picks'][:, -1]).sum()))
        for scope in ('both', 'restricted'):
            verdict = r[scope][:, i]
            table[scope] = d.counts(truth, base, verdict)
        table['proof'] = int(((r['count'][:, i] > 0) & (truth == 'PENETRATION')).sum())
        table['full_vs_method'] = d.paired(truth, whole, r['both'][:, i], group)
        table['event'] = {}
        for evt in np.unique(y['event']):
            match = y['event'] == evt
            table['event'][evt] = d.counts(truth[match], base[match], r['both'][match, i])
        if i in (1, 2):
            best = a['scores'][:, :, 0] == plan['maxima'][:, i, None, None]
            if i == 2:
                best &= np.arange(2)[None, :, None] == a['side'][:, None, None]
            missed = (truth == 'PENETRATION') & (base == 'PASS')
            benefit = ((bank > 0) & missed[:, :, None]).sum(-1)
            require(best.any((1, 2)).all(), 'maximum set')
            table['own_side_peak_limit'] = [
                int(np.where(best, benefit, 4).min((1, 2)).sum()),
                int(np.where(best, benefit, -1).max((1, 2)).sum())]
        if i < 3:
            tied = plan['ties'][:, i] > 1
            zero = plan['maxima'][:, i] == 0
            table.update(tied=int(tied.sum()), zero=int(zero.sum()),
                         max_ties=int(plan['ties'][:, i].max()))
            for label, select in [('zero', zero), ('nonzero', ~zero),
                                  ('single', ~tied), ('tied_peak', tied)]:
                table[label] = d.counts(truth[select], base[select], r['both'][select, i])
        result[name] = table
    return result


def main(out, root, transfer, pin, bounds, g):
    require(pin == TRANSFER and f.EXTRA[0] == 'rgb_delta', 'F provenance')
    meta = check(transfer, pin)
    require(meta['script'] == digest(f.__file__) and meta['controlled'] == digest(d.__file__),
            'frozen scripts')
    panel = d.Archive(root, 'panel')
    a = _npz(transfer/'addresses.npz', meta['addresses'],
             ('side', 'base', 'gaps', 'axes', 'pose', 'prefix', 'common', 'z_old', 'ids',
              'coarse', 'affinity', 'weights', 'donors', 'picks', 'scores', 'changed'))
    chosen = plan(panel, a)
    first = d.seal(out/'requests.npz', chosen)
    q = _npz(out/'requests.npz', first, chosen)
    r = reply(panel, a, q['picks'])
    second = d.seal(out/'replies.npz', r)
    r = _npz(out/'replies.npz', second, r)
    from experiments.E4_67C14_relations.overlap import private
    y = private(transfer, meta, ['truth', 'group', 'base', 'verdict', 'count', 'event'])
    j = f.METHODS.index('rgb_delta')
    require(np.array_equal(y['base'], a['base'])
            and np.array_equal(r['restricted'][:, -1], y['verdict'][:, 0, j])
            and np.array_equal(r['count'][np.arange(d.N), -1, a['side']], y['count'][:, 0, j]),
            'F wide decision replay')
    require(g == 'c75339eb409f35ad1e70fd5f0a3377133350e0833aae0eb48e0b836e279f1865',
            'G provenance')
    gm = check(bounds, g)
    bank = _npz(bounds/'measurements.npz', gm['measurements'], ('counts',))['counts']
    reg = _npz(bounds/'schedule.npz', gm['schedule'],
               ('ids', 'axes', 'pose', 'signature', 'top', 'position'))
    require(all(np.array_equal(reg[k], a[k]) for k in ('ids', 'axes', 'pose'))
            and np.array_equal(reg['signature'], a['common']), 'G registration')
    report = score(a, q, r, y, bank)
    dump(out/'done.json', dict(script=digest(__file__), transfer=pin, bounds=g, requests=first,
                               replies=second, summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4], Path(sys.argv[5]), sys.argv[6])
