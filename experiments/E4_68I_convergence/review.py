"""I3, F3 train. One independent departure reread per disputed action.

All addresses precede the first payment. Physical flags precede the private
label and response-bank joins. No advisory changes an execution decision.
"""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68G_relations.compare import PUBLIC, TARGET
from experiments.E4_68G_relations.feedback import digest, flags, predictions, seal
from experiments.E4_68H_relations.interval import measure


PRED = 'd2cbffb757bf44ca9fb819120dd406cdabd9afe95df3b37a7f2c7dc0a232210f'
G4 = '3376f7290548036a85bfb7da541fb4b36981706682512612a3f6093f4993e135'
REPLIES = 'b9ecdedd6447af9be123d4eb55e8d901ce2ded1e0a41ad30920585c17147008d'
METHODS = ('geometry', 'motion', 'point', 'site', 'shifted', 'uniform', 'route_a', 'route_b')
EXTRA = np.arange(144) != 78
FEE = int(EXTRA.sum()) * len(f.FRAMES)
FLAGS = ('hit', 'refute', 'missing', 'border', 'gap')
SHAPE = (39, 34)


def routes(a, b, geometry, motion, point, site, random_patch):
    """Tie order is row major. A and B only route between two real queries."""
    f.check(a != b, 'not a disagreement')
    f.check(all(x.shape == (f.PATCHES,) and np.isfinite(x).all()
                for x in (geometry, motion, point, site)), 'priority grid')
    p, m = int(point.argmax()), int(motion.argmax())
    shift = np.roll(point.reshape(30, 52), 26, axis=1)
    return dict(geometry=int(geometry.argmax()), motion=m, point=p, site=int(site.argmax()),
                shifted=int(shift.argmax()), uniform=int(random_patch),
                route_a=p if a else m, route_b=p if b else m)


def plan(z, k, action, a, b, site, point):
    rng = np.random.default_rng(f.SEED)
    drawn = rng.integers(f.PATCHES, size=a.shape)
    center = np.zeros_like(a)
    rows = []
    y, x = np.divmod(np.arange(f.PATCHES), 52)
    for h, end in enumerate(action):
        basis = f.motion_basis(end)
        ray = f.rays(12*x+6, 12*y+6, k[h], basis)
        projected = end @ basis
        center[h] = f.projected(z[h, 2], ray, projected).any(1)
        hints = f.priorities(z[h], ray, projected, np.ones(len(end)), site[h])
        for d in np.flatnonzero(a[h] ^ b[h]):
            choice = routes(a[h, d], b[h, d], hints['geometry'][d], hints['motion'][d],
                            point[h, d], site[h, d], drawn[h, d])
            rows.extend(dict(h=h, d=int(d), method=name, patch=p, a=int(a[h, d]),
                             b=int(b[h, d]), center=int(center[h, d]))
                        for name, p in choice.items())
    return center, rows


def observe(tile, rays, actions, d):
    """An old pixel can lose local support. Unrelated evidence remains intact."""
    counts = f.review(tile, rays, actions)
    bits = {k: int(v[d]) for k, v in flags(tile, counts).items()}
    pixel = measure(tile, rays, actions)
    conflict, cleared, moving = (pixel[name][d].any(0).reshape(3, 144)
                                 for name in ('conflict', 'cleared', 'moving'))
    f.check(bits['hit'] == conflict[2, EXTRA].any() and bits['refute'] == cleared.any()
            and not (cleared & ~conflict).any(), 'local support mismatch')
    remaining = conflict[:2] & ~cleared[:2]
    return dict(**bits, valid=int((tile.reshape(3, 144)[:, EXTRA] > 0).sum()),
                fee=FEE, moving=int(moving[2, EXTRA].any()),
                old_remaining=int(remaining.sum()), cleared=int(cleared.sum()),
                conflict_pixels=int(conflict[2, EXTRA].sum()),
                refute_with_hit=int(bits['refute'] and bits['hit']),
                refute_with_old=int(bits['refute'] and remaining.any()))


def read_paid(root, plans, centers, k, actions):
    yy, xx = np.indices((12, 12))
    rows = []
    for h, (folder, kin, end) in enumerate(f.requests(root)):
        center, buy = f.reader(folder)
        f.check(np.array_equal(center, centers[h]) and np.array_equal(k[h], kin)
                and np.allclose(end, actions[h], rtol=0., atol=1.e-9), 'public alignment')
        basis = f.motion_basis(actions[h])
        for row in plans:
            if row['h'] != h:
                continue
            p = row['patch']
            tile = buy(p)
            f.check(np.array_equal(tile[:, 6, 6], center[:, p]), 'changed center')
            y, x = divmod(p, 52)
            rays = f.rays(12*x+xx, 12*y+yy, kin, basis)
            receipt = observe(tile, rays, end @ basis, row['d'])
            rows.append(dict(**row, **receipt))
    return rows


def check_book(rows, a, b):
    expected = [(h, d, name) for h, d in zip(*np.where(a ^ b), strict=True) for name in METHODS]
    f.check([(r['h'], r['d'], r['method']) for r in rows] == expected, 'receipt roster')
    for r in rows:
        h, d = r['h'], r['d']
        f.check(0 <= r['patch'] < f.PATCHES and r['a'] == a[h, d] and r['b'] == b[h, d]
                and r['fee'] == FEE and 0 <= r['valid'] <= FEE, 'receipt identity or fee')


def count(mask):
    return int(np.count_nonzero(mask))


def split(mask, y, contact):
    return dict(n=count(mask), danger=count(mask & y), free=count(mask & ~(y | contact)),
                contact=count(mask & contact))


def warnings(alarm, y, contact):
    return dict(alerts=count(alarm), missed=count(~alarm & y),
                false_free=count(alarm & ~(y | contact)), false_contact=count(alarm & contact))


def concentration(a, b, y):
    def groups(mask):
        return mask.reshape(-1, 3 * mask.shape[-1]).sum(1)
    first, second = groups(a & ~b & y), groups(b & ~a & y)
    return dict(a_only=first.tolist(), b_only=second.tolist(),
                parents_with_both=count((first > 0) & (second > 0)),
                matched_within_parent=int(np.minimum(first, second).sum()),
                net_one_sided=int(abs(first-second).sum()))


def expected_same_count(mask, chosen, y, contact):
    """Equal-size uniform support inside each history, including singletons."""
    result = {}
    for name, truth in [('danger', y), ('free', ~(y | contact)), ('contact', contact)]:
        result[name] = sum(int(p.sum()) * float(t[m].mean())
                           for m, p, t in zip(mask, chosen, truth, strict=True) if m.any())
    return result


def shadow(a, b, center, support):
    return (a & b) | ((a ^ b) & (center | support))


def summarize(rows, a, b, center, y, contact):
    disputed = a ^ b
    h, d = np.where(disputed)
    f.check([(r['h'], r['d']) for r in rows] == list(zip(h, d, strict=True)), 'arm roster')
    signals = {}
    for key in ('hit', 'moving', 'refute', 'refute_with_hit', 'refute_with_old',
                'gap', 'missing', 'border', 'sync', 'source', 'static',
                'sync_added', 'source_added', 'static_added'):
        mask = np.zeros_like(a)
        mask[h, d] = [r[key] for r in rows]
        signals[key] = mask
    # Same ticket is the finest common address of the sparse annotations.
    # Co-occurrence does not assert identity of the pixel or a material point.
    support = signals['hit']
    signals['direct'] = signals['source'] | signals['static']
    signals['annotated'] = signals['direct'] | signals['sync']
    for key in ('source', 'static', 'direct', 'sync', 'annotated'):
        signals['hit_and_'+key] = support & signals[key]
        signals['new_projection_and_'+key] = support & ~center & signals[key]
        signals[key+'_without_hit'] = signals[key] & ~support
    signals['hit_without_annotation'] = support & ~signals['annotated']
    signals['new_projection'] = signals['hit'] & ~center
    signals['no_projection'] = disputed & ~(signals['hit'] | center)
    signals['empty'] = np.zeros_like(a)
    signals['empty'][h, d] = [r['valid'] == 0 for r in rows]
    signals['partial'] = np.zeros_like(a)
    signals['partial'][h, d] = [0 < r['valid'] < FEE for r in rows]
    positive = signals['hit']
    advisory = shadow(a, b, center, positive)
    free = ~(y | contact)
    by_parent = [dict(group=i, requests=count(disputed[s]),
                      incremental=split(signals['new_projection'][s], y[s], contact[s]),
                      shadow=warnings(advisory[s], y[s], contact[s]))
                 for i in range(13) for s in (slice(i*3, i*3+3),)]
    return dict(tickets=len(rows), extra_depth=sum(r['fee'] for r in rows),
                valid=sum(r['valid'] for r in rows),
                events={k: split(v, y, contact) for k, v in signals.items()},
                only_a=split(positive & a, y, contact), only_b=split(positive & b, y, contact),
                same_history_random=expected_same_count(disputed & ~center,
                                                       signals['new_projection'], y, contact),
                shadow=warnings(advisory, y, contact),
                positive_only=warnings((a & b) | positive, y, contact),
                exceeds_both=bool(count(advisory & y) > max(count(x & y) for x in (a, b))
                                  and all(count(advisory & t) <= min(count(x & t) for x in (a, b))
                                          for t in (free, contact))),
                parents=by_parent)


def paired(before, after, y, contact):
    """Signed changes count new support less lost support by physical class."""
    gained, lost = after & ~before, before & ~after
    plus, minus = split(gained, y, contact), split(lost, y, contact)
    net = {key: plus[key] - minus[key] for key in plus}
    return dict(gained=plus, lost=minus, net=net)


def paired_methods(arms, baseline, a, b, center, y, contact):
    h, d = np.where(a ^ b)
    def grid(rows, key):
        mask = np.zeros_like(a)
        mask[h, d] = [row[key] for row in rows]
        return mask

    fields = {}
    for name, rows in arms.items():
        hit = grid(rows, 'hit')
        direct = grid(rows, 'source') | grid(rows, 'static')
        sync = grid(rows, 'sync')
        fields[name] = dict(hit=hit, direct=direct, sync=sync,
                            supported_annotation=hit & (direct | sync),
                            shadow=shadow(a, b, center, hit))
    comparisons = {}
    for before, after in (('geometry', 'point'), ('motion', 'point'), ('motion', 'site'),
                          ('motion', 'route_a'), ('point', 'route_a'), ('route_b', 'route_a'),
                          ('shifted', 'point'), ('uniform', 'point')):
        change = {key: paired(value, fields[after][key], y, contact)
                  for key, value in fields[before].items()}
        change['different_address'] = sum(u['patch'] != v['patch']
                                          for u, v in zip(arms[before], arms[after], strict=True))
        comparisons[after+'_vs_'+before] = change
    shadow_vs = {name: {key: paired(baseline[key], masks['shadow'], y, contact)
                        for key in ('a', 'b', 'center_only')} for name, masks in fields.items()}
    return comparisons, shadow_vs


def score(rows, a, b, center, target, bank):
    check_book(rows, a, b)
    f.check(digest(target) == TARGET and digest(bank) == REPLIES, 'scorer edition')
    with np.load(target, allow_pickle=False) as data:
        y, contact, tables = data['y'], data['contact'], f.annotations(data)
    f.check(y.shape == contact.shape == SHAPE and count(y) == 345 and count(contact) == 4
            and not (y & contact).any(), 'class roster')
    with np.load(bank, allow_pickle=False) as data:
        f.check(np.array_equal(center, data['center']), 'center conflict')
        flags_by_address = {k: data[k] for k in FLAGS}
    actions = []
    for row in rows:
        h, d, p = row['h'], row['d'], row['patch']
        f.check(all(row[k] == v[h, d, p] for k, v in flags_by_address.items()), 'receipt drift')
        labels = {}
        for key in ('sync', 'source', 'static'):
            t = tables[key]
            labels[key] = int(t['noncenter'][h, d, p])
            labels[key+'_added'] = int(labels[key] and not t['center'][h, d].any())
        actions.append(dict(**row, **labels, danger=int(y[h, d]), contact=int(contact[h, d]),
                            shadow=int(row['center'] or row['hit'])))
    arms = {m: [r for r in actions if r['method'] == m] for m in METHODS}
    summaries = {m: summarize(book, a, b, center, y, contact) for m, book in arms.items()}
    disputed = a ^ b
    masks = dict(both=a & b, neither=~(a | b), a_only=a & ~b, b_only=b & ~a,
                 disputed=disputed, disputed_center=disputed & center)
    for d, name in ((0, 'original'), (1, 'stop')):
        masks[name] = disputed & (np.arange(34) == d)
    masks['alternatives'] = disputed & (np.arange(34) > 1)
    ceiling = {'hit': flags_by_address['hit']}
    ceiling.update({k: tables[k]['noncenter'] for k in ('sync', 'source', 'static')})
    bounds = {k: split(disputed & t.any(-1), y, contact) for k, t in ceiling.items()}
    bounds['new_projection'] = split(disputed & ~center & ceiling['hit'].any(-1), y, contact)
    baseline = dict(a=a, b=b, intersection=a & b, union=a | b,
                    center_only=shadow(a, b, center, np.zeros_like(a)))
    comparisons, shadow_vs = paired_methods(arms, baseline, a, b, center, y, contact)
    return actions, dict(paired=comparisons, shadow_vs=shadow_vs, census=split(np.ones_like(y), y, contact),
                         strata={k: split(mask, y, contact) for k, mask in masks.items()},
                         concentration=concentration(a, b, y), offline_any_address=bounds,
                         baseline={k: warnings(v, y, contact) for k, v in baseline.items()},
                         methods=summaries, decision=None, execution=None)


def main(out, root, public, target, updated, mapped, labels):
    pred, learned = updated/'pred.npz', mapped/'learned.npz'
    f.check(digest(public) == PUBLIC and digest(pred) == PRED and digest(learned) == G4,
            'frozen editions')
    with np.load(public, allow_pickle=False) as data:
        z = data['z'][:, f.FRAMES].reshape(39, 3, -1).astype(float)
        k, action = data['k'], data['action']
    risk, site, point, _ = predictions(learned)
    with np.load(pred, allow_pickle=False) as data:
        pa, pb = data['free'], data['static_free']
        f.check(np.array_equal(risk, data['g4']) and all(x.shape == SHAPE and np.isfinite(x).all()
                and ((0. <= x) & (x <= 1.)).all() for x in (pa, pb)), 'forecast identity')
    a, b = pa >= .5, pb >= .5
    center, plans = plan(z, k, action, a, b, site, point)
    out.mkdir(parents=True, exist_ok=True)
    files = {}

    def save(name, records):
        f.csv_write(out/name, records)
        files[name] = digest(out/name)

    save('plans.csv', plans)
    rows = read_paid(root, plans, z, k, action)
    check_book(rows, a, b)
    save('receipts.csv', rows)
    actions, report = score(rows, a, b, center, target, labels/'replies.npz')
    save('actions.csv', actions)
    f.check(all(digest(out/name) == pin for name, pin in files.items()), 'ledger drift')
    seal(out, **report, files=files, public=PUBLIC, target=TARGET, predictions=PRED, g4=G4,
         replies=REPLIES, seed=f.SEED, cost_unit='noncenter depth requested incl invalid',
         fee=FEE, frames=f.FRAMES.tolist(), scope='F3 train, independent disputed requests',
         rule='A=free B=static_free. Shadow = both OR (xor AND (center OR hit)).',
         link='Same action and ticket only. Sparse labels never establish same pixel or first impact.',
         limits='Projected support only. A miss never clears an action. No execution authority.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
