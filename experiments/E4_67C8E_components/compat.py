"""Offline physical review of one or two previously sealed addresses."""
import numpy as np

from experiments.E4_67C2_local.geometry import check


def _choice(values, eligible):
    ids = np.flatnonzero(eligible)
    pick = int(ids[values[ids].argmax()]) if len(ids) else -1
    tie = len(ids) == 2 and values[0] == values[1]
    return dict(pick=pick, tie=bool(tie), values=values.tolist())


def inspect_pair(rays, hist):
    """Use only sealed local summaries. Histograms retain distant and missing mass."""
    rays = np.asarray(rays, dtype=float)
    hist = np.asarray(hist, dtype=float)
    check(rays.shape in ((1, 80), (2, 80)) and hist.shape == (len(rays), 82),
          'one or two registered addresses')
    check(np.isfinite(rays).all() and ((0 <= rays) & (rays <= 4)).all()
          and np.equal(rays, np.floor(rays)).all(), 'four ray counts')
    check(np.isfinite(hist).all() and ((0 <= hist) & (hist <= 1)).all()
          and np.allclose(hist.sum(1), 1., atol=1e-10, rtol=0.), 'whole-block mass')
    available = np.ones(len(hist), dtype=bool)
    measured = hist[:, :81].sum(1) > 0
    depth = hist[:, :80]
    bands = depth.reshape(-1, 8, 10).sum(2)
    queries = rays.reshape(-1, 8, 10).sum(2)
    return dict(
        first=_choice((np.arange(len(hist)) == 0).astype(int), available),
        fine=_choice((rays*depth).sum(1)/4, measured),
        coarse=_choice((queries*bands).sum(1)/4, measured),
        middle=_choice(bands[:, 1], measured),
        cover=_choice(rays.sum(1), available),
    )


def assess(order, truth):
    """Evaluate the frozen choices with this candidate's pixel-level witnesses."""
    y = np.asarray(truth)
    check(y.shape in ((1,), (2,)) and y.dtype.kind == 'b', 'candidate witnesses')
    first = bool(y[0])
    second = len(y) == 2 and bool(y[1])
    scores = {}
    for name, entry in order.items():
        p = entry['pick']
        values = entry['values']
        check(len(values) == len(y) and -1 <= p < len(y), 'choice registration')
        hit = p >= 0 and bool(y[p])
        scores[name] = dict(hit=int(hit), swap=int(p == 1), gain=int(hit and not first),
                            loss=int(first and not hit), tie=int(entry['tie']),
                            unknown=int(p < 0), positive=int(p >= 0 and values[p] > 0))
    return dict(any_hit=int(first or second), only_first=int(first and not second),
                only_second=int(second and not first), has_second=int(len(y) == 2),
                scores=scores)
