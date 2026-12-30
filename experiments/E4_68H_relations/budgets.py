"""H2 offline audit for one locked four-ticket pool. No movement decisions."""
import numpy as np

from .choice import retain


KINDS = ('first', 'sum', 'cover', 'gap_sum', 'gap_cover')


def audit(book, free, trigger, sync, source, y, contact, prior, forecasts):
    """Count each candidate once, with half-second support slots reported separately.

    Only the original order has G triggers. Reordering uses sealed predictions.
    Losses refer to the shared four noncentre tickets, including for sparse
    annotations. Missing a labelled point gives no evidence of clearance.
    """
    hit = book['hit']
    for data, tail in ((hit, (4, 2)), (free, (2,)), (sync, (4,)), (source, (4,)),
                       (y, ()), (contact, ())):
        if data.shape != (39, 34, *tail) or data.dtype != bool:
            raise ValueError('invalid evidence or label array')
    if (y & contact).any() or prior.shape != y.shape or not ((0 <= prior) & (prior <= 1)).all():
        raise ValueError('invalid roster or G4 probability')
    if trigger.shape != (39, 4) or trigger.dtype.kind not in 'iu' or not ((0 <= trigger) & (trigger < 34)).all():
        raise ValueError('invalid trigger')
    first = np.tile(np.arange(4), (39, 1))
    for plans in forecasts.values():
        if set(plans) != set(KINDS) or not np.array_equal(plans['first'], first):
            raise ValueError('unexpected prefix controls')
        for order in plans.values():
            if order.dtype.kind not in 'iu' or not np.array_equal(np.sort(order, axis=1), first):
                raise ValueError('invalid order')

    def classes(mask):
        return dict(block=int((mask & y).sum()), free=int((mask & ~y & ~contact).sum()),
                    contact=int((mask & contact).sum()))

    centers = free.any(-1)
    baseline = (prior >= .5) | centers
    all_slots = hit.any(2)
    projected = all_slots.any(-1)
    all_sync = sync.any(2) & y
    unique_sync = (sync.sum(2) == 1) & y
    all_source = source.any(2) & y
    own = trigger[:, None] == np.arange(34)[None, :, None]

    def evidence(selected, trigger_only=False):
        allowed = np.zeros((39, 4), bool)
        allowed[np.arange(39)[:, None], selected] = True
        access = allowed[:, None] & own if trigger_only else allowed[:, None]
        slots = (hit & access[..., None]).any(2)
        found = slots.any(-1)
        synced = (sync & access).any(2) & y
        located = (source & access).any(2) & y
        return found, dict(
            slots=int(slots.sum()), gap_slots=int((slots & ~free).sum()),
            lost_gap_slots=int((all_slots & ~free & ~slots).sum()),
            hit=int(found.sum()), projected_added=classes(found & ~centers),
            sync=int(synced.sum()), lost_sync=int((all_sync & ~synced).sum()),
            lost_unique_sync=int((unique_sync & ~synced).sum()),
            source=int(located.sum()), lost_source=int((all_source & ~located).sum()))

    def prefixes(order, trigger_only=False):
        rows = {}
        for n in (1, 2, 4):
            found, row = evidence(order[:, :n], trigger_only)
            row['new_warning'] = classes(found & ~baseline)
            rows[str(n)] = row
        return rows

    # Pay for four before inspecting replies to retain two. Never reconstruct
    # warnings after eviction. Suppress free coverage only for pair selection.
    kept = {}
    for kind in KINDS:
        active = hit & ~free[:, :, None] if kind.startswith('gap_') else hit
        selected = retain(active, kind.removeprefix('gap_'))
        kept[kind] = evidence(selected)[1]
    orders = {arm: {kind: prefixes(order) for kind, order in plans.items()}
              for arm, plans in forecasts.items()}
    cost = {str(n): dict(tickets=39*n, extra_depth=39*n*3*143) for n in (1, 2, 4)}
    cost['retain'] = dict(**cost['4'], kept=39*2)
    return dict(
        cost=cost, base=dict(roster=classes(np.ones_like(y)), g4=classes(prior >= .5),
                             centers=classes(centers), warning=classes(baseline),
                             unique_sync=int(unique_sync.sum())),
        uncovered_four=dict(no_projection=int((y & ~centers & ~projected).sum()),
                            missed=int((y & ~baseline & ~projected).sum()),
                            no_sync=int((y & ~all_sync).sum()), no_source=int((y & ~all_source).sum())),
        trigger=prefixes(first, True), shared=prefixes(first), orders=orders, retain=kept)
