"""Final latent and fixed-input last-step contrasts under the E4.15 panel."""
from itertools import product

import numpy as np

from experiments.E4_02_history.analyze import check
from experiments.E4_15_revisit import metrics as revisit


ARMS = ('final', 'left', 'right', 'controlled')
IDS = tuple(product(revisit.SEEDS, revisit.SIDES, (0, 1), (0, 1)))


class _Tensors:
    """Allow lazy file-backed maps without materialising a second panel."""

    def __init__(self, source, shape, negate):
        self.source = source
        self.shape = shape
        self.negate = negate

    def __getitem__(self, key):
        x = self.source[key]
        check(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.shape == self.shape
              and np.isfinite(x).all(), ('invalid tensor', key))
        # E4.15 uses v_without - v_with for a negative Euler step. Here both
        # the final state and the native last-step result are already updated.
        return -x if self.negate else x


def _controlled(left, right):
    """Pair the anchors before aggregating layouts. Both share the same target."""
    norm2 = left['reference_sq']
    check(norm2 == right['reference_sq'], 'anchor reference mismatch')
    a, b = [(np.asarray(left[k], dtype=float) + np.asarray(right[k], dtype=float))*.5
            for k in ('match_dots', 'away_dots')]
    return dict(seed=left['seed'], side=left['side'], other=left['other'], n=left['n'],
                reference_sq=norm2, match=float(a.sum()/norm2), away=float(b.sum()/norm2),
                interaction=float((a-b).sum()/norm2), dot=float((a-b).sum()),
                match_dots=a.tolist(), away_dots=b.tolist(), contributions=((a-b)/norm2).tolist())


def recount(rows):
    """Audit the public projection rows and reproduce the joint decision."""
    check(set(rows) == set(ARMS), 'arm names')
    indexed, summary, norms = {}, {}, {}
    for arm in ARMS:
        lookup = {}
        for row in rows[arm]:
            key = row['seed'], row['side'], row['other'], row['n']
            check(key not in lookup, 'duplicate panel key')
            norm2 = row['reference_sq']
            check(0. < norm2 < np.inf and norms.setdefault(key[:2], norm2) == norm2,
                  'inconsistent reference norm')
            check(all(np.isfinite(row[k]).all() for k in
                      ('match_dots', 'away_dots', 'contributions', 'match', 'away', 'interaction', 'dot')),
                  'nonfinite projection')
            lookup[key] = row
        check(set(lookup) == set(IDS), 'panel keys')
        indexed[arm] = lookup
        # Recompute every scalar and time contribution from the archived dots.
        summary[arm] = revisit.aggregate([lookup[k] for k in IDS])
    for key in IDS:
        expected = _controlled(indexed['left'][key], indexed['right'][key])
        check(expected == indexed['controlled'][key], ('anchor mean mismatch', key))
    summary['joint'] = summary['final']['passed'] and summary['controlled']['passed']
    return summary


def evaluate(final, left, right, target):
    """Return four row lists and the E4.15 summaries for updated FP32 archives."""
    shape = target[IDS[0][:2] + (0,)].shape
    check(len(shape) == 4 and shape[1] == 4 and min(shape) > 0, 'expected C x 4 x H x W')
    reference = _Tensors(target, shape, False)
    rows = {}
    for arm, tensors in (('final', final), ('left', left), ('right', right)):
        prediction = _Tensors(tensors, shape, True)
        rows[arm] = [revisit.contrast(prediction, reference, *key) for key in IDS]
    rows['controlled'] = [_controlled(a, b) for a, b in zip(rows['left'], rows['right'], strict=True)]
    return rows, recount(rows)
