"""Offline C5 sibling interventions. No optimization, purchases or policy updates."""
from itertools import permutations
from math import comb
from pathlib import Path

import numpy as np
import torch

from experiments.E4_68A_relation import contrast, train
from wms.safemove import require


DIRECTIONS = ('remove', 'add')  # Recipient is dangerous, then normal.
ARMS = ('support', 'other', 'whole', 'B15', 'B33', 'top1', 'top2',
        'equal_support', 'equal_control')


def match(geo, norm, support):
    """Choose disjoint sites without consulting logits, using both recipients' geometry."""
    eligible = np.flatnonzero(~support & (norm > 0))
    sites = np.flatnonzero(support)
    if len(eligible) < len(sites) or (norm[sites] == 0).any():
        return None
    # RMS discrepancy across both recipients, available prefixes and ten normalized
    # geometry channels. Break ties by sitewise H displacement then address order.
    x = geo[..., :-2]
    dist = ((x[:, :, :, None] - x[:, :, None, :])**2).mean(axis=(0, 1, 4))
    candidates = np.array(list(permutations(eligible, len(sites))))
    gap = dist[sites, candidates].mean(1)
    scale_gap = ((norm[sites]-norm[candidates])**2).mean(1)
    best = np.lexsort((scale_gap, gap))[0]
    return candidates[best], float(np.sqrt(gap[best]))


def prior(model, x, g):
    """Neutral response only. Neither truth, support nor future prefixes enter."""
    state = model.observe(x, g)
    flags = torch.zeros(state.shape[:-1], dtype=torch.bool)
    hazard, source, _, _ = model.read(state, flags)
    z = hazard[:, :, 0].logcumsumexp(1)
    site = source[:, :, 0].logcumsumexp(1)
    require(z.shape == g.shape[:2] and site.shape == g.shape[:3] and
            z.dtype == site.dtype == torch.float64 and
            bool(z.isfinite().all() & site.isfinite().all()), 'invalid CPU reader output')
    return z.numpy(), site.numpy()


def exchanges(model, x, g, masks, scales):
    """One mask per [recipient, site, layer]. Keep both time slots and all subcells."""
    donor = x.flip(0)
    result = []
    # At D=2048 one native FP64 pair is 4.5 MiB. Materialize at most eight pairs.
    for start in range(0, len(masks), 8):
        selected = torch.from_numpy(np.stack(masks[start:start+8]))
        changed = torch.where(selected[:, :, :, None, None, :, None], donor, x)
        for i, step in enumerate(scales[start:start+8]):
            if step != 1.:
                changed[i].lerp_(x, 1.-step)
        z, _ = prior(model, changed.flatten(0, 1), g.repeat(len(selected), 1, 1, 1))
        result.append(z.reshape(len(selected), 2, -1))
    return np.concatenate(result)


def subsets(k):
    """Row b contains exactly the support sites for which bit i of b is set."""
    return (np.arange(1 << k)[:, None] & (1 << np.arange(k))) != 0


@torch.no_grad()
def evaluate(model, x, g, support):
    require(x.shape[:5] == (2, 9, 4, 2, 2) and g.shape[0] == 2 and
            g.shape[2:] == (9, 12) and torch.equal(g[0, ..., -2:], g[1, ..., -2:]),
            'movement or site alignment')
    require(x.device.type == g.device.type == 'cpu' and x.dtype == g.dtype == torch.float64
            and not model.training and bool(x.isfinite().all() & g.isfinite().all()),
            'expected finite FP64 CPU evaluation')
    require(support.shape == (9,) and support.dtype == bool and 2 <= support.sum() <= 6,
            'C5 direct support')
    base, site = prior(model, x, g)
    # Rank each recipient independently before consulting support labels.
    top = np.argsort(-site[:, -1], axis=1, kind='stable')[:, :2]
    masks, scales = [], []

    def add(tiles, layer=slice(None), step=1.):
        mask = np.zeros((2, 9, 2), bool)
        mask[:, :, layer] = tiles
        masks.append(mask)
        scales.append(step)

    for included in subsets(int(support.sum())):
        mask = np.zeros(9, bool)
        mask[support] = included
        add(mask[:, None])
    size = len(masks)
    add(~support[:, None])
    add(True)
    add(support, 0)
    add(support, 1)
    for n in (1, 2):
        add((top[:, :n, None] == np.arange(9)).any(1)[:, :, None])
    norm = (x[1]-x[0]).flatten(1).norm(dim=1).numpy()
    target = float(np.linalg.norm(norm[support]))
    control = match(g.numpy(), norm, support)
    info = dict(target_l2=target, control_l2=None, step=None, geometry_rms=None, control=None,
                match_status='size' if support.sum() > 4 else 'zero_distance')
    if control is not None:
        order, rms = control
        length = float(np.linalg.norm(norm[order]))
        step = min(target, length)
        info.update(control_l2=length, step=step, geometry_rms=rms, match_status='matched',
                    control=' '.join(map(str, order)))
        add(support[:, None], step=step/target)
        add(np.isin(np.arange(9), order)[:, None], step=step/length)
    z = exchanges(model, x, g, masks, scales)
    np.testing.assert_allclose(z[0], base, atol=1.e-10, rtol=1.e-9)
    names = ARMS if control is not None else ARMS[:-2]
    # The full support is the last row of the power set. All other arms follow it.
    return z, dict(zip(names, z[size-1:], strict=True)), top, info


def effects(logits, direction):
    """Positive means change toward the donor's label. A tie at zero is an alert."""
    sign = 2*direction-1
    z = logits[:, direction, -1]
    return sign*(z-z[0]), sign*((z >= 0).astype(int)-int(z[0] >= 0))


def coalition(delta, crossed, k):
    """Exact order-averaged marginal logit and threshold structure without monotonicity."""
    included = subsets(k)
    require(delta.shape == crossed.shape == (len(included),) and
            delta[0] == crossed[0] == 0 and np.isfinite(delta).all(), 'power set')
    weight = np.array([1/(k*comb(k-1, i)) for i in range(k)])
    wins = np.flatnonzero(crossed == 1)
    required = included[wins].all(0) if len(wins) else np.zeros(k, bool)
    stats = dict(min_cross=int(included[wins].sum(1).min()) if len(wins) else None,
                 disjoint=int(((wins[:, None] & wins) == 0).any()),
                 indispensable=int(required.sum()), winning_sets=len(wins))
    rows = []
    for i in range(k):
        bit = 1 << i
        omit = len(delta)-1-bit
        before = np.flatnonzero(~included[:, i])
        marginal = delta[before+bit]-delta[before]
        value = weight[included[before].sum(1)] @ marginal
        rows.append(dict(single=delta[bit], single_cross=crossed[bit],
                         omit=delta[omit], omit_cross=crossed[omit],
                         last=delta[-1]-delta[omit], shapley=value,
                         required=int(required[i])))
    np.testing.assert_allclose(sum(r['shapley'] for r in rows), delta[-1], atol=1.e-10, rtol=1.e-9)
    stats.update(single_cross=sum(r['single_cross'] == 1 for r in rows),
                 omit_cross=sum(r['omit_cross'] == 1 for r in rows),
                 minus_singles=delta[-1]-sum(r['single'] for r in rows))
    return stats, rows


def pair_rows(key, model, x, g, ids, counts):
    support = counts > 0
    sites = np.flatnonzero(support)
    k = len(sites)
    z, arms, top, meta = evaluate(model, x, g, support)
    power = z[:1 << k]
    rows, details = [], []
    for d, direction in enumerate(DIRECTIONS):
        delta, crossing = effects(power, d)
        stats, values = coalition(delta, crossing, k)
        ident = dict(key, direction=direction)
        for i, a in enumerate(sites):
            details.append(dict(ident, bit=i, position=a, tile=ids[a], points=counts[a],
                                **values[i]))
        base = z[0, d]
        row = dict(ident, **meta, **stats, supports=k, positions=' '.join(map(str, sites)),
                   first=top[d, 0], second=top[d, 1], first_hit=int(support[top[d, 0]]),
                   before=base[-1], short_before=base[0])
        for arm in ARMS:
            fields = dict(after=None, delta=None, probability=None, cross=None, short=None)
            if arm in arms:
                after = arms[arm][d]
                change, flip = effects(np.stack((z[0], arms[arm])), d)
                p, q = np.exp(-np.logaddexp(0., -np.array([base[-1], after[-1]])))
                fields.update(after=after[-1], delta=change[1], probability=(2*d-1)*(q-p),
                              cross=flip[1], short=after[0]-base[0])
            row.update({arm+'_'+name: v for name, v in fields.items()})
        row.update(layer_interaction=row['support_delta']-row['B15_delta']-row['B33_delta'],
                   context_interaction=row['whole_delta']-row['support_delta']-row['other_delta'])
        rows.append(row)
    return rows, details, z


def summarize(rows):
    """One observation per pair and direction. Never pool seeds or count subsets as trials."""
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    require(pairs and all(a['pair'] == b['pair'] and (a['direction'], b['direction']) == DIRECTIONS
                          for a, b in pairs), 'unpaired recipients')
    result = dict(n=len(pairs), arms={}, coalition={}, match_status={
        reason: sum(a['match_status'] == reason for a, _ in pairs)
        for reason in ('size', 'zero_distance', 'matched')})
    for arm in ARMS:
        valid = [(a, b) for a, b in pairs if a[arm+'_delta'] is not None]
        entry = dict(n=len(valid), both_cross=sum(
            int(a[arm+'_cross'] == b[arm+'_cross'] == 1) for a, b in valid))
        for d, direction in enumerate(DIRECTIONS):
            if not valid:
                continue
            values = [pair[d] for pair in valid]
            delta = np.array([r[arm+'_delta'] for r in values])
            flip = np.array([r[arm+'_cross'] for r in values])
            entry[direction] = dict(
                positive=int((delta > 0).sum()), negative=int((delta < 0).sum()),
                cross=int((flip == 1).sum()), reverse=int((flip == -1).sum()),
                positive_no_cross=int(((delta > 0) & (flip == 0)).sum()),
                mean_logit=float(delta.mean()), median_logit=float(np.median(delta)),
                mean_probability=float(np.mean([r[arm+'_probability'] for r in values])),
                above_short=sum(int(r[arm+'_delta'] > abs(r[arm+'_short'])) for r in values))
            if arm == 'equal_support':
                entry[direction]['selective'] = sum(int(r['equal_support_delta'] > max(
                    abs(r['equal_control_delta']), abs(r['equal_support_short']))) for r in values)
        result['arms'][arm] = entry
    for d, direction in enumerate(DIRECTIONS):
        values = [pair[d] for pair in pairs]
        won = [r for r in values if r['support_cross'] == 1]
        result['coalition'][direction] = dict(
            eligible=sum(int((r['before'] >= 0) == (d == 0)) for r in values),
            full=len(won), full_without_single=sum(int(r['single_cross'] == 0) for r in won),
            full_survives_each_omission=sum(int(r['omit_cross'] == r['supports']) for r in won),
            full_fails_each_omission=sum(int(r['omit_cross'] == 0) for r in won),
            subset_but_not_full=sum(int(r['winning_sets'] > 0 and r['support_cross'] != 1)
                                    for r in values),
            disjoint=sum(r['disjoint'] for r in values),
            minimum={str(k): sum(r['min_cross'] == k for r in values)
                     for k in (None, 1, 2, 3, 4, 5, 6)},
            **{field: float(np.mean([r[field] for r in values])) for field in
               ('minus_singles', 'layer_interaction', 'context_interaction')})
    return result


def run(out, raw, geom, ids, counts, truth, models):
    """Recompute prior and all intervention logits with the supplied sealed held folds."""
    truth, pairs = contrast.validate(ids, counts, truth)
    require(models and all(len(value) == 6 for value in models.values()) and
            raw.shape == (336, 9, 4, 2, 2, 2048) and geom.shape == (336, 3, 9, 12),
            'expected C5 capture and six-fold models')
    summary = dict(models={}, scope=(
        'Offline C5 sensitivity. No issued actions, replies or refitting. Mixtures may be '
        'off distribution. S is the dangerous sibling’s physical support at this prefix, '
        'used only for retrospective diagnostics. Top1 and top2 use each recipient’s own '
        'prior. Positive is toward donor truth. Crossing uses logit >= 0. Both directions '
        'reuse a pair, and pairs reuse layouts. Interaction is combined minus separate '
        'signed logit changes. Shapley averages marginal changes over insertion orders in S. '
        'Minimum counts swaps needed to cross in this model, not physical sources needed. '
        'Eligible means the recipient originally classified correctly. Disjoint counts '
        'pairs with two nonoverlapping crossing subsets. Matched controls have equal count, '
        'minimum normalized geometry RMS across both siblings, then minimum sitewise L2 '
        'discrepancy. Both group displacements shrink to the smaller normalized L2. '
        'Selective requires a larger signed logit change than the absolute matched control '
        'and absolute 0.4 m change. Unsupported tiles can still contain context.'),
        archive=('Each key in group_subsets.npz is the archive column in groups.csv. Axes '
                 'are intervention, remove/add, prefix through the requested distance. '
                 'Rows 0..2^k-1 are all subsets, bit positions in group_sites.csv. Then '
                 'other, whole, B15, B33, top1, top2, and if matched equal_support and '
                 'equal_control. All entries are cumulative FP64 risk logits.'))
    rows, details, data = [], [], {}
    folds = train.s.chosen.old.FOLD
    for name, checkpoints in models.items():
        current = []
        for pair, (pos, neg) in enumerate(pairs['event']):
            p, side, j = map(int, pos)
            n = int(neg[0])
            event = 'remove' if p % 7 == 0 else 'move'
            fold = int(folds[p])
            require(pos[1:] == neg[1:] and p//7 == n//7 and fold == folds[n] and
                    (p % 7, n % 7) == ((0, side+1) if event == 'remove' else (side+5, 0)),
                    'sibling orientation')
            model, stats = checkpoints[fold]
            ix = [2*p+side, 2*n+side]
            x, g = train.normalize(raw[ix].double(), geom[ix, :j+1], stats)
            key = dict(model=name, pair=pair, fold=fold, layout=p//7, event=event, danger=p,
                       normal=n, normal_truth=truth[neg], side=side, metres=contrast.METRES[j],
                       archive=f'g{len(data)}')
            pair_data, tiles, data[key['archive']] = pair_rows(
                key, model, x, g, ids[p, side], counts[pos])
            current.extend(pair_data)
            details.extend(tiles)
        strata = {event: [r for r in current if r['event'] == event] for event in ('remove', 'move')}
        require([len(v) for v in strata.values()] == [120, 72], 'C5 event pairs')
        report = {k: summarize(v) for k, v in dict(all=current, **strata).items()}
        report['family'] = [summarize([r for r in current if r['fold'] == i]) for i in range(6)]
        summary['models'][name] = report
        rows.extend(current)
    out = Path(out)
    hashes = {f: contrast.write(out/f, items) for f, items in
              (('groups.csv', rows), ('group_sites.csv', details))}
    hashes['group_subsets.npz'] = train.s.chosen.d.seal(out/'group_subsets.npz', data)
    return summary, hashes
