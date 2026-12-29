"""C10-F replay. Keep the target universe fixed across three physical read patterns."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.prepare import save, sha
from experiments.E4_67C9_motion.physical import verify_input
from experiments.E4_67C9_motion.score import dispatch
from wms.safemove import require
from wms.smb import Development

from .corridor import PREP
from .field_eval import LIVE, N, evidence, pairs, risk_strata, sealed
from .separability import records, read
from .sparse import SLOTS, CELLS

PIXELS = {'block': 144, 'one': 1, 'four': 4}
REGISTRY = Path('docs/goal/E4_67C10')


def load_addresses(p, pins):
    meta = json.loads((p/'done.json').read_bytes())
    require(int((p/'exit').read_text()) == 0 and meta['parts'] == pins
            and sha(p/'addresses.npz') == meta['addresses'], 'address source')
    with np.load(p/'addresses.npz', allow_pickle=False) as f:
        require(f.files and len(f.files) == len(set(f.files)), 'unique method names')
        return dict(f)


def check_budget(a, grid, live):
    k = 144//PIXELS[grid]
    require(a.shape == live.shape+(k,) and a.dtype == np.int32 and not a[~live].any()
            and a.min() >= 0 and a.max() < N, 'address shape, type, stop or range')
    if k > 1:
        chosen = np.sort(a[live], axis=-1)
        require((np.diff(chosen, axis=-1) > 0).all() and
                (chosen//CELLS == np.repeat(np.arange(SLOTS), k//SLOTS)).all(),
                'duplicate or slot quota')


def proposals(prior, model, previous, first, live):
    require(not (set(prior) & set(model)) and
            {'prior_block', 'prior_one', 'prior_four'} <= set(prior), 'control collision')
    a = {**prior, **model}
    for name, x in a.items():
        source, grid = name.rsplit('_', 1)
        require(source and grid in PIXELS and all(source+'_'+k in a for k in ('one', 'four')),
                'method grids')
        check_budget(x, grid, live)
        if name in model:
            require(source in first, 'unknown network')
            if grid == 'block':
                require(np.array_equal(x[..., 0][live], first[source][..., 0][live]),
                        'block differs from E')
    require(np.array_equal(previous['keep'], np.nonzero(live)[1].reshape(len(live), -1)),
            'C10-E non-stop order')
    for grid in ('one', 'four'):
        key = 'prior_'+grid
        require(np.array_equal(a[key][live], previous[key].reshape(-1, 144//PIXELS[grid])),
                'prior differs from E')
        geo = 'geo_'+grid
        require(geo not in a, 'reserved name')
        raw = previous[geo]
        require(raw.dtype.kind in 'iu' and raw.min() >= 0 and raw.max() < N, 'geo type')
        a[geo] = np.zeros_like(a[key])
        a[geo][live] = raw.reshape(-1, a[key].shape[-1])
        check_budget(a[geo], grid, live)
    return a


def load_truth(rows, ix):
    # E verifies action angles, length, clock and common camera rays before replay.
    truth = {'block': evidence(rows, ix)}
    for grid in ('one', 'four'):
        truth[grid] = np.empty_like(truth['block'])
    for idx in np.ndindex(ix.shape[:2]):
        ids = ix[idx]
        raw = read(rows[f'{ids[0]//34+231:03d}'], f'{ids[0]//34+231:03d}', 'targets')
        for grid in ('one', 'four'):
            value = raw[grid].reshape(34, N)[ids % 34]
            require(value.dtype == np.uint8 and value.max() <= PIXELS[grid], 'grid data')
            truth[grid][idx] = value
    require(np.all(truth['one']+truth['four'] <= truth['block']), 'nested measurement counts')
    return truth


def open_rows(points, addr):
    return np.take_along_axis(points, addr, axis=-1).sum(-1, dtype=np.int32)


def cost(addr, pixels):
    # Within one history every block on a fixed grid uses the same pixel offsets.
    return np.array([len(np.unique(row[LIVE]))*pixels for row in
                     addr.reshape(-1, 34, addr.shape[-1])]).reshape(addr.shape[:2])


def rates(numerator, denominator):
    mask = denominator > 0
    return numerator[mask]/denominator[mask]


def replay(points, addr, grid, support, scene, separate, masks):
    counts = open_rows(points, addr)
    hit = counts > 0
    crossed = np.stack([open_rows(points, np.roll(addr, s, axis=1)) > 0 for s in (1, 2)])
    u, v = separate
    joint = hit.ravel()[u] & hit.ravel()[v]
    p = points.reshape(-1, N)
    a = addr.reshape(len(p), -1)
    swapped = (open_rows(p[u], a[v]) > 0) & (open_rows(p[v], a[u]) > 0)
    unique = cost(addr, PIXELS[grid])
    scenes = np.broadcast_to(scene[:, None, None], support.shape)
    def tab(m):
        return np.bincount(scenes[m], minlength=len(np.unique(scene)))
    den = tab(support)
    raw = np.stack([tab(hit), tab(crossed[0]), tab(crossed[1])])
    history = rates(raw[0]-.5*(raw[1]+raw[2]), den)
    report = dict(hits=int(hit.sum()), unique_pixels=int(unique.sum()),
                  confirmed_points=int(counts.sum()), swap_hits=raw[1:].sum(1).tolist(),
                  joint=int(joint.sum()), action_swap_joint=int(swapped.sum()),
                  scene_recall=float(rates(raw[0], den).mean()) if den.any() else None,
                  scene_history_gap=float(history.mean()) if len(history) else None,
                  by_scene=raw[0].tolist(),
                  strata_hits={k: int(hit[mask].sum()) for k, mask in masks.items()})
    detail = dict(counts=counts, crossed=crossed, joint=joint, swapped=swapped,
                  cost=unique, scene_counts=raw)
    return report, detail


def contrast(a, b, h, g, den):
    delta = rates(np.asarray(a['by_scene'])-b['by_scene'], den)
    require(len(delta) >= 2, 'insufficient scenes')
    leave = (delta.sum()-delta)/(len(delta)-1)
    return [int((h & ~g).sum()), int((g & ~h).sum()), a['joint']-b['joint'],
            int((delta > 0).sum()), int((delta < 0).sum()),
            float(delta.mean()), float(leave.min()), float(leave.max())]


def contrasts(methods, hits, den):
    out = {}
    for key, result in methods.items():
        source, grid = key.rsplit('_', 1)
        references = ['prior_'+grid]
        if source.startswith('H_'):
            seed = source[2:]
            references += [m+'_'+seed+'_'+grid for m in
                           ('ray', 'Z', 'rgb', 'global_H', 'shift_H', 'replace')]
            references.append('greedy_'+grid)
        if grid != 'block':
            references.append(source+'_block')
        for ref in references:
            if key != ref and ref in methods:
                out[key+'-'+ref] = contrast(result, methods[ref], hits[key], hits[ref], den)
    return out


def main(out, root, prep, sparse, field, prior, model, *parts):
    verify_input(prep)
    require(sha(prep/'done.json') == PREP, 'registered development intake')
    with (REGISTRY/'D/runs.csv').open() as f:
        expected = {row['task']: row['evidence_sha256'] for row in csv.DictReader(f)}
    first, pins = sealed(field, parts)
    require(pins == [expected[f'cx27part{i}'] for i in range(3)], 'D pins')
    with (REGISTRY/'Sparse/runs.csv').open() as f:
        old, = [r for r in csv.DictReader(f) if r['task'] == 'cx27sparse1']
    require(sha(sparse/'done.json') == old['evidence_sha256'], 'sparse pin')
    previous, baseline, learned = [load_addresses(p, pins) for p in (sparse, prior, model)]
    require(json.loads((model/'done.json').read_bytes())['field'] == sha(field/'done.json')
            and {k.rsplit('_', 1)[0] for k in learned} == set(first), 'field provenance')
    require(set(baseline) == {'prior_block', 'prior_one', 'prior_four',
                              'greedy_one', 'greedy_four'}, 'prior set')
    ix, y, gate, scenes = dispatch(Development(root, split='dev'), prep)
    live = np.empty((90, 34), dtype=bool)
    live.ravel()[ix] = LIVE
    methods = proposals(baseline, learned, previous, first, live)
    masks, risk = risk_strata(parts[0].parent, y, gate)
    truth = load_truth(records(parts), ix)
    support = truth['block'].any(-1)
    u, v, _, separate = dict(pairs(support, truth['block']))['action']
    disjoint = u[separate], v[separate]
    pools = {k: int(t.any(-1).sum()) for k, t in truth.items()}
    require(pools == dict(block=342, one=318, four=330) and separate.sum() == 202,
            'fixed D coverage')
    scene = np.unique(scenes, return_inverse=True)[1]
    den = np.bincount(np.broadcast_to(scene[:, None, None], ix.shape)[support], minlength=22)
    strata = {k: [int(v.sum()), int(support[v].sum())] for k, v in masks.items()}
    report = dict(commands=int(live.sum()), stops=int((~live).sum()), pools=pools,
                  gross_pixels=int(live.sum())*144, disjoint=int(separate.sum()),
                  scene_support=den.tolist(), strata=strata,
                  contrast_columns=['only_left', 'only_right', 'joint_delta', 'scene_wins',
                                    'scene_losses', 'scene_delta', 'loo_min', 'loo_max'],
                  methods={})
    arrays = dict(ix=ix, scene=scene, support=support, disjoint=np.stack(disjoint), **masks)
    hits = {}
    for name, x in sorted(methods.items()):
        grid = name.rsplit('_', 1)[1]
        addr = x.reshape(-1, x.shape[-1])[ix]
        result, detail = replay(truth[grid], addr, grid, support, scene, disjoint, masks)
        if name in previous:
            totals = json.loads((REGISTRY/'Sparse/summary.json').read_bytes())['totals']
            for metric, old_metric in [('hits', 'hits'), ('unique_pixels', 'unique_pixels'),
                                       ('confirmed_points', 'physical_points')]:
                require(result[metric] == totals[name+'_'+old_metric], 'sparse replay')
        report['methods'][name] = result
        hits[name] = detail['counts'] > 0
        arrays.update({k+'_'+name: v for k, v in detail.items()})
    report['contrasts'] = contrasts(report['methods'], hits, den)
    with (out/'cases.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    save(out/'summary.json', report)
    save(out/'done.json', dict(cases=sha(out/'cases.npz'), summary=sha(out/'summary.json'),
                              prep=PREP, parts=pins, risk=risk, sparse=sha(sparse/'done.json'),
                              field=sha(field/'done.json'), prior=sha(prior/'done.json'),
                              model=sha(model/'done.json')))
    print('audited', len(methods), 'methods and', len(report['contrasts']), 'contrasts')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
