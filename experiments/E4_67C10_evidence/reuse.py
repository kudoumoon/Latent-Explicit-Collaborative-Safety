"""C10-J. Exact replay of history-level caches against each candidate's own geometry."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C9_motion.prepare import save, sha
from scripts.gpu_prepared import prepared
from wms.safemove import require
from .cross_eval import (PIXELS, SLOTS, CELLS, LIVE, N, proposals, load_addresses, load_truth,
                         sealed, contrast, replay, records, open_rows)
from .specificity import registered


def shared(x, grid):
    """Vote by action count only. A cache is independent of the requested target index."""
    k = 144//PIXELS[grid]
    require(x.shape[-2:] == (34, k), 'bank width')
    slots = 1 if k == 1 else SLOTS
    result = []
    for row in x.reshape(-1, 34, k):
        votes = np.bincount(row[LIVE].ravel(), minlength=N).reshape(slots, -1)
        chosen = np.argsort(-votes, axis=-1, kind='stable')[:, :k//slots]
        require((np.take_along_axis(votes, chosen, axis=1) > 0).all(), 'missing nominations')
        result.append((chosen+np.arange(slots)[:, None]*(N//slots)).ravel())
    return np.stack(result).reshape(*x.shape[:-2], k).astype(np.int32)


def transfer(truth, bank):
    """Integer counts, [history, target action, proposed-by action]."""
    n, m, width = bank.shape
    require(truth.shape[:2] == (n, m), 'bank layout')
    index = bank.reshape(n, 1, -1).expand(n, m, -1)
    return truth.gather(2, index).reshape(n, m, m, width).sum(-1, dtype=torch.int32)


def load(f, prior, model, sparse, field, parts):
    receipt = registered(f, 'F', 'cx27crossscore2')
    src = json.loads((f/'done.json').read_bytes())
    pins = [registered(p, 'D', f'cx27part{i}') for i, p in enumerate(parts)]
    for name, parent, stage, job in [
            ('prior', prior, 'F', 'prior1'), ('model', model, 'F', 'cross2'),
            ('field', field, 'E', 'field1'), ('sparse', sparse, 'Sparse', 'sparse1')]:
        require(registered(parent, stage, 'cx27'+job) == src[name], name)
    require(src['parts'] == pins and sha(f/'cases.npz') == src['cases']
            and sha(f/'summary.json') == src['summary'], 'audit inputs')
    with np.load(f/'cases.npz', allow_pickle=False) as data:
        cases = dict(data)
    summary = json.loads((f/'summary.json').read_bytes())
    ix = cases['ix']
    require(ix.shape == (30, 3, 34) and np.array_equal(np.sort(ix.ravel()), np.arange(3060)),
            'bank permutation')
    live = np.empty((90, 34), dtype=bool)
    live.ravel()[ix] = LIVE
    first, _ = sealed(field, parts)
    methods = proposals(*(load_addresses(p, pins) for p in (prior, model, sparse)), first, live)
    require(len(methods) == 49 and set(methods) == set(summary['methods']), 'complete replay')
    orig = {k: x.reshape(-1, x.shape[-1])[ix] for k, x in methods.items()}
    caches = {k: shared(x, k.rsplit('_', 1)[1]) for k, x in orig.items()}
    truth = load_truth(records(parts), ix)
    require(np.array_equal(truth['block'].any(-1), cases['support']), 'whole map')
    return receipt, orig, caches, truth, cases, summary


def audit(truth, addr, cache, grid, detail, row, name, device_truth):
    live = np.flatnonzero(LIVE)
    bank = torch.as_tensor(addr[:, :, LIVE, :].reshape(90, len(live), -1),
                           dtype=torch.long, device=device_truth.device)
    matrix = transfer(device_truth, bank).cpu().numpy()
    observed = detail['counts_'+name]
    require(np.array_equal(matrix.diagonal(axis1=1, axis2=2),
                           observed[:, :, LIVE].reshape(90, -1)), 'native counts')
    aligned = np.broadcast_to(cache[..., None, :], addr.shape).copy()
    aligned[:, :, ~LIVE] = 0
    tile = torch.as_tensor(cache.reshape(90, 1, -1), dtype=torch.long,
                           device=device_truth.device).expand(-1, len(live), -1)
    fixed = device_truth.gather(2, tile).sum(-1, dtype=torch.int32).cpu().numpy()
    require(np.array_equal(fixed, open_rows(truth, aligned)[:, :, LIVE].reshape(90, -1)),
            'fixed replay')
    scene, support = detail['scene'], detail['support']
    masks = {k: detail[k] for k in ('H_only_block', 'H_only_free', 'physical_only_block',
                                    'physical_only_free')}
    u, v = detail['disjoint']
    check, raw = replay(truth, addr, grid, support, scene, (u, v), masks)
    require(check == row and np.array_equal(raw['counts'], observed), 'F full replay '+name)
    result, values = replay(truth, aligned, grid, support, scene, (u, v), masks)
    hit = values['counts'] > 0
    native = observed > 0
    by_anchor = (matrix > 0).sum(axis=(0, 1))
    require(result['unique_pixels'] == 90*144 and result['joint'] == result['action_swap_joint'],
            'per-history reuse')
    result.update(native_hits=row['hits'], native_cost=row['unique_pixels'],
                  gained=int((hit & ~native).sum()), lost=int((~hit & native).sum()),
                  uniform_hits=float(by_anchor.mean()), per_anchor=by_anchor.tolist(),
                  other_hits=float((by_anchor.sum()-native.sum())/(len(live)-1)))
    return result, hit, matrix, values


def main(out, control, card, task, *upstream):
    f, prior, model, sparse, field, *parts = upstream
    receipt, orig, caches, truth, detail, summary = load(f, prior, model, sparse, field, parts)
    print('frozen', len(orig), flush=True)
    lease = prepared(control, card, task, 4096, 25)
    save(out/'lease.json', lease)
    report = dict(native=receipt, supports=summary['scene_support'], gross=summary['gross_pixels'],
                  pixels_per_history=144, anchors=np.flatnonzero(LIVE).tolist(),
                  contrast_columns=summary['contrast_columns'], methods={}, contrasts={})
    arrays = {k: detail[k] for k in ('ix', 'scene', 'disjoint', 'support')}
    hits = {}
    for grid in PIXELS:
        points = truth[grid]
        dev = torch.as_tensor(points[:, :, LIVE].reshape(90, -1, N), device='cuda')
        for name, x in orig.items():
            if name.rsplit('_', 1)[1] != grid:
                continue
            r, h, matrix, raw = audit(points, x, caches[name], grid, detail,
                                      summary['methods'][name], name, dev)
            report['methods'][name] = r
            hits[name] = h
            arrays['cache_'+name] = caches[name]
            arrays['cross_'+name] = matrix
            arrays.update({k+'_'+name: a for k, a in raw.items()})
            print(name, r['native_hits'], r['hits'], r['uniform_hits'], flush=True)
        del dev
    den = np.asarray(summary['scene_support'])
    for name, h in hits.items():
        source, grid = name.rsplit('_', 1)
        if source.startswith('H_'):
            refs = [m+'_'+source[2:]+'_'+grid for m in
                    ('ray', 'rgb', 'Z', 'shift_H', 'replace', 'global_H')]
            refs += [m+'_'+grid for m in ('prior', 'greedy', 'geo')]
            for other in refs:
                if other in hits:
                    a, b = (report['methods'][k] for k in (name, other))
                    report['contrasts'][name+'-'+other] = contrast(a, b, h, hits[other], den)
    with (out/'cases.npz').open('xb') as fp:
        np.savez_compressed(fp, **arrays)
    save(out/'summary.json', report)
    save(out/'done.json', dict(cases=sha(out/'cases.npz'), summary=sha(out/'summary.json'),
                              lease=sha(out/'lease.json'), cross=receipt,
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    dest, ctl, index, task, *src = sys.argv[1:]
    main(Path(dest), Path(ctl), int(index), task, *map(Path, src))
