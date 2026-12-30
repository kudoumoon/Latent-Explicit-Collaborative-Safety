"""H2 ticket selection per history. Each action and time interval is one slot."""
import numpy as np


def _slots(values, policy):
    if not isinstance(policy, str) or policy not in ('first', 'sum', 'cover'):
        raise ValueError('expected first, sum or cover')
    if not isinstance(values, np.ndarray) or values.shape != (39, 34, 4, 2):
        raise ValueError('expected [39 histories, 34 actions, 4 tickets, 2 intervals]')
    return values.transpose(0, 2, 1, 3).reshape(39, 4, 68)


def order(chance, policy):
    """Commit a [39, 4] permutation from pre-query OOF probabilities alone.

    For cover, score each ticket by sum(p * product(1 - p_selected)) over
    slots. This independence approximation discounts overlap for ranking.
    There is no update from observed replies. Ties use geometry order.
    """
    p = _slots(chance, policy)
    if p.dtype.kind != 'f' or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('expected finite floating probabilities in [0, 1]')
    result = np.tile(np.arange(4), (39, 1))
    if policy == 'first':
        return result

    p = p.astype(np.float64, copy=False)
    rows = np.arange(39)
    remaining = np.ones((39, 68))
    chosen = np.zeros((39, 4), dtype=bool)
    for i in range(4):
        # Canonical summation order makes ties invariant to candidate permutations.
        gain = np.sort(p * remaining[:, None, :], axis=-1).sum(axis=-1)
        if policy == 'sum':
            return np.argsort(-gain, axis=1, kind='stable')
        gain[chosen] = -np.inf
        ticket = gain.argmax(axis=1)
        result[:, i] = ticket
        chosen[rows, ticket] = True
        remaining *= 1. - p[rows, ticket]
    return result


def retain(active, policy):
    """Keep two of four paid tickets per history using departure supports.

    Sum ranks individual support counts. Cover tests all six pairs and
    chooses the lexicographically first pair with maximum union size.
    """
    hits = _slots(active, policy)
    if hits.dtype != np.bool_:
        raise ValueError('expected boolean paid supports')
    if policy == 'first':
        return np.tile(np.arange(2), (39, 1))
    if policy == 'sum':
        return np.argsort(-hits.sum(axis=-1), axis=1, kind='stable')[:, :2]
    left, right = np.triu_indices(4, k=1)
    union = (hits[:, left] | hits[:, right]).sum(axis=-1)
    return np.column_stack((left, right))[union.argmax(axis=1)]
