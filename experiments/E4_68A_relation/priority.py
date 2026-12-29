"""Budget curves for the same independently reviewed requests and fixed nominations."""
import numpy as np

from wms.safemove import require
from . import replay


def profile(score, positive, cap):
    require(score.ndim == 1 and positive.shape == score.shape and
            np.isfinite(score).all(), 'scores')
    order = np.argsort(-score, kind='stable')
    hits = np.flatnonzero(positive[order])+1
    return dict(requests=len(order), fixed=int((hits <= cap).sum()), hit_ranks=hits.tolist(),
                tie=replay.serve.tie_stats(score, positive, cap))


def compare(out, models):
    # No new answer is consulted. Read the exhaustive, charged one-tile control.
    with np.load(out/'replay_reference.npz', allow_pickle=False) as f:
        passed = f['base'] == 'PASS'
    curves = {}
    with np.load(out/'replay_paid.npz', allow_pickle=False) as f:
        for nominee in ('C24_H', 'geometry', 'C16_RGB', 'C26', 'both6801'):
            paid = f['self__'+nominee+'__always__paid']
            require(np.array_equal(paid[0] >= 0, passed), 'exhaustive payment')
            addr = paid[0][passed].astype(int)
            positive = paid[1][passed] > 0
            result = {}
            for name, model in models.items():
                if name in ('blind', 'drop'):
                    continue
                signals = dict(risk=model['risk'][passed],
                               source=model['site'][passed][np.arange(len(addr)), addr],
                               q=model['q'][passed][np.arange(len(addr)), addr])
                long = np.broadcast_to(np.arange(3) > 0, passed.shape)[passed]
                result[name] = {k: dict(all=profile(s, positive, 28),
                                        nonshort=profile(s[long], positive[long], 28))
                                for k, s in signals.items()}
            curves[nominee] = result
    return curves
