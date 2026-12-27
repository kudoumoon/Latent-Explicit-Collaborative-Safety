"""C11-B4. Offline localization of B3 witnesses in aligned history triads."""
import numpy as np

from wms.safemove import require
from .ray import COLS, ROWS, TICKS


SLOTS = len(TICKS) - 1
CELLS = ROWS * COLS
PER_SLOT = 12


def _select(scores):
    """Use only this history's scores, including at unmeasured addresses."""
    n = len(scores)
    first = scores.argmax(axis=1)
    slots = scores.reshape(n, SLOTS, CELLS)
    ordered = np.argsort(-slots, axis=-1, kind='stable')
    plan = ordered[:, :, :PER_SLOT] + np.arange(SLOTS)[:, None] * CELLS
    plan = plan.reshape(n, SLOTS * PER_SLOT)
    require(((plan == first[:, None]).sum(axis=1) == 1).all(), 'first choice absent or repeated')
    return first, plan


def _rate(count, total):
    return float(count / total) if total else None


def _scene_rates(success, scene_index, sizes):
    rates = np.bincount(scene_index, weights=success) / sizes
    mean = _rate(rates.sum(), len(rates))
    if len(rates) < 2:
        return mean, None
    leave = (rates.sum() - rates) / (len(rates) - 1)
    return mean, [float(leave.min()), float(leave.max())]


def _comparison(own, other):
    """Descriptive address counts conditional on W, without pixel-level inference."""
    wins = int((own > other).sum())
    ties = int((own == other).sum())
    return dict(n=len(own), wins=wins, ties=ties, losses=len(own)-wins-ties,
                win_rate=_rate(wins, len(own)), tie_rate=_rate(ties, len(own)))


def summarize(scores, mask, eligible, groups, scenes, probabilities=True):
    """Count forced top-1 and stratified hit@144 over all histories.

    The two cyclic controls transfer addresses to the original recipient.
    same_address compares the owner against the higher peer score and each
    peer separately. A tie against the higher score is a joint first place.
    When probabilities is true, the top-1 logit predicts success of this one
    nomination, including failures from missing data and histories without W.
    """
    scores, mask, eligible, groups, scenes = map(np.asarray, (scores, mask, eligible, groups, scenes))
    require(scores.ndim == 2 and scores.shape[1] == SLOTS * CELLS
            and scores.dtype == np.float64 and np.isfinite(scores).all(), 'dense FP64 scores')
    n = len(scores)
    rows = np.arange(n)
    require(mask.shape == eligible.shape == scores.shape and mask.dtype == eligible.dtype == bool
            and not (mask & ~eligible).any(), 'B3 mask outside eligible addresses')
    require(groups.shape == (n // 3, 3) and groups.dtype.kind in 'iu'
            and np.array_equal(np.sort(groups.ravel()), rows), 'triad partition')
    require(scenes.shape == (n,) and scenes.dtype.kind in 'iu'
            and (scenes[groups] == scenes[groups[:, :1]]).all(), 'triad scenes')
    require((eligible[groups] == eligible[groups[:, :1]]).all()
            and (mask[groups].sum(axis=1) <= 1).all(), 'B3 triad eligibility or exclusivity')

    first, plan = _select(scores)
    _, scene_index, sizes = np.unique(scenes, return_inverse=True, return_counts=True)

    def evaluate(donors):
        top = first[donors]
        chosen = plan[donors]
        success = mask[rows, top]
        selected = mask[rows[:, None], chosen]
        hit = selected.any(axis=1)
        scene_top1, leave_top1 = _scene_rates(success, scene_index, sizes)
        scene_hit144, leave_hit144 = _scene_rates(hit, scene_index, sizes)
        return dict(top1=int(success.sum()), hit144=int(hit.sum()), w144=int(selected.sum()),
                    missing1=int((~eligible[rows, top]).sum()),
                    missing144=int((~eligible[rows[:, None], chosen]).sum()),
                    scene_top1=scene_top1, scene_hit144=scene_hit144,
                    leave_top1=leave_top1, leave_hit144=leave_hit144)

    no_w = ~mask.any(axis=1)
    owner, address = np.nonzero(mask)
    out = dict(n=n, no_w=int(no_w.sum()), missing=int((~eligible).sum()), w=len(owner),
               **evaluate(rows))
    own = scores[owner, address]
    peers = {}
    for step in (1, 2):
        donors = np.empty_like(rows)
        donors[groups] = np.roll(groups, -step, axis=1)
        key = f'peer{step}'
        out[key] = evaluate(donors)
        peers[key] = scores[donors[owner], address]
    comparison = _comparison(own, np.maximum(peers['peer1'], peers['peer2']))
    for key, other in peers.items():
        comparison[key] = _comparison(own, other)
    out['same_address'] = comparison

    if probabilities:
        z = scores[rows, first]
        success = mask[rows, first]
        confidence = np.exp(-np.logaddexp(0., -z))
        high = z >= np.log(9.)  # Exact odds boundary for 0.9, before sigmoid rounding.
        count = int(high.sum())
        correct = int((high & success).sum())
        out['brier'] = _rate(((confidence - success)**2).sum(), n)
        out['high90'] = dict(n=count, correct=correct, coverage=_rate(count, n),
                             precision=_rate(correct, count), no_w=int((high & no_w).sum()),
                             missing=int((high & ~eligible[rows, first]).sum()))
    return out
