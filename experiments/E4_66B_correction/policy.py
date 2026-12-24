"""Physical adjudication and query selection. No scene labels or oracle access."""
import numpy as np

from wms.spatial import EPS, Body, distances

HEADS = ('av', 'joint', 'positive', 'feedback')
ROUTES = ('gap', 'length', *HEADS, *('swap_' + k for k in HEADS))
LENGTHS = np.tile([.4, .6, .8], 2)


def schedule(decisions, gap, scores):
    eligible = np.flatnonzero(np.asarray(decisions) == 'PASS')
    priorities = {'gap': -np.asarray(gap), 'length': LENGTHS}
    for name, values in scores.items():
        values = np.asarray(values, dtype=float)
        if name not in HEADS or not np.isfinite(values).all():
            raise ValueError('unknown or nonfinite head')
        priorities[name] = values
        priorities['swap_' + name] = np.roll(values, 3)
    result = {}
    for name, values in priorities.items():
        if len(values) != 6 or not np.isfinite(values[eligible]).all():
            raise ValueError('invalid priority')
        order = np.lexsort((eligible, -LENGTHS[eligible], -values[eligible]))
        result[name] = int(eligible[order[0]]) if len(order) else -1
    return result


def witness(points, path):
    if not len(points):
        return -1
    margin = distances(points, path, Body.half) - Body.radius
    if not np.isfinite(margin).all():
        raise ValueError('nonfinite margin')
    i = int(margin.argmin())
    return i if margin[i] < -EPS else -1


def resolve(v3, support, hold):
    v3 = np.asarray(v3)
    if v3.shape != support.shape or not np.isin(v3, ['PASS', 'REJECT', 'UNKNOWN']).all():
        raise ValueError('decision schema')
    return np.where((v3 == 'PASS') & support, 'UNKNOWN' if hold else 'REJECT', v3)
