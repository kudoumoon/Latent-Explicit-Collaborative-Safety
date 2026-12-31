"""M29. Trusted training-side reader for preselected non-centre depths.

The native NPZ archives require decoding an entire history. Only the requested
pixels leave this reader. Count these logical reads separately from disk I/O.
"""
import json
from pathlib import Path

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from wms import smb, smb_diverse
from . import expand, transfer


SHAPE = (195, 49, 360, 624)


def _addresses(ids, queries):
    check(ids.dtype.kind in 'iu' and ids.shape == (162,)
          and (ids >= 0).all() and (ids < SHAPE[0]).all()
          and (ids[1:] > ids[:-1]).all(), 'M23 history order')
    q = np.asarray(queries)
    check(q.dtype.kind in 'iu' and q.ndim == 2 and q.shape[1] == 4,
          'expected integer [history, frame, row, column]')
    check((q >= 0).all() and (q < SHAPE).all() and (q[:, 1] >= 24).all(),
          'pixel outside recent observations')
    h, t, y, x = q.astype(np.intp, copy=False).T
    check(np.isin(h, ids).all(), 'ineligible history')
    check(not ((y % 12 == 6) & (x % 12 == 6)).any(), 'already available centre')
    keys = np.ravel_multi_index((h, t, y, x), SHAPE)
    unique, inverse = np.unique(keys, return_inverse=True)
    return np.unravel_index(unique, SHAPE), inverse.reshape(-1)


def _public(data, ids):
    receipt = data/'done.json'
    check(digest(receipt) == transfer.wide.DATA, 'M3 edition')
    meta = json.loads(receipt.read_bytes())
    check(digest(data/'public.npz') == meta['public'], 'M3 public observations')
    with np.load(data/'public.npz', allow_pickle=False) as source:
        public = {k: source[k] for k in ('pose', 'k', 'z', 'valid', 'action', 'rgb')}
    check(np.array_equal(ids, np.flatnonzero(transfer.eligible(public['pose']))),
          'M23 eligible histories')
    return public


def _read_history(root, row, native, public, h, index):
    sample = smb.checked(smb_diverse.load(root, native, depth=True), 'diverse', True)
    expand.check_plan(sample)
    calibration = Path(row['path'])/'calibration.json'
    check(calibration.resolve(strict=True) == calibration, 'calibration path')
    meta = json.loads(smb_diverse._verified(calibration, row['calibration_sha256']))
    check(meta['intact'] and meta['query_index'] == 48, 'r4 query')
    expand.verify_arrays(sample, meta['fields'])
    _, centres = expand.sensor_views(sample)
    check(all(np.array_equal(centres[k], v[h]) for k, v in public.items()),
          f'M3 sensor alignment at history {h}')
    z = sample['depth_m'][index].astype(np.float64)
    check(np.isfinite(z).all() and (z >= 0).all()
          and np.array_equal(z > 0, sample['valid'][index]), 'invalid depth reply')
    return z


def fetch(data, p0, root, ids, queries):
    """Return axial metres in input order, with zero for an invalid measurement.

    Each integer query is (global history, frame, y, x). Repeated requests share
    one lookup. No caller-visible result is produced if any check fails.
    """
    ids = np.asarray(ids)
    (h, t, y, x), inverse = _addresses(ids, queries)
    public = _public(Path(data), ids)
    rows, eligible = expand.roster(Path(p0), Path(root))
    z = np.empty(len(h), dtype=np.float64)
    histories, starts = np.unique(h, return_index=True)
    stops = np.append(starts, len(h))[1:]
    for i, start, stop in zip(histories, starts, stops, strict=True):
        row = rows[i]
        span = slice(start, stop)
        index = (t[span], y[span], x[span])
        z[span] = _read_history(Path(root), row, eligible[row['trial']], public, i, index)
    return z[inverse]
