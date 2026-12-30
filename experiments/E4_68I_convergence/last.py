"""I6. Frozen F3 train addresses, one departure frame per disputed request."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68F_relations.targets import Pack
from experiments.E4_68G_relations.feedback import CHANNELS, digest, predictions, seal
from . import review as i3


REVIEW = 'be78d3f63b357333fea7d8ae8afd6adc09f9a3185420516b5db7ce97774e3c93'
PLANS = '41f23f396b739e53b56d836b770b644c1f08672d7ff659d1b3154f4e10c8a501'
METHODS = ('geometry', 'reply_hit', 'gap_geometry', 'gap_reply')
FRAME = 48
FEE = 143
DY, DX = np.divmod(np.flatnonzero(i3.EXTRA), 12)


def schedule(previous, prediction):
    """Use the pre-existing center projection, never the outcome of a purchase."""
    result = []
    for row in previous:
        if row['method'] != 'geometry':
            continue
        geo = row['patch']
        hit = prediction[row['h'], row['d']]
        f.check(hit.shape == (f.PATCHES,) and np.isfinite(hit).all()
                and ((0 <= hit) & (hit <= 1)).all(), 'hit prediction')
        first = int(hit.argmax())
        gap = not row['center']
        addresses = (geo, first, geo if gap else first, first if gap else geo)
        for name, p in zip(METHODS, addresses, strict=True):
            result.append(dict(row, method=name, patch=p, prediction=float(hit[p])))
    return result


def authenticate(root):
    """Hash each observation once before service. Never return observation contents."""
    pack = Pack(root)
    checked = []
    for i in range(1, 14):
        prefix = f'Sample_{i:06d}/'
        lineage = pack.read(prefix+'metadata/lineage.json')['histories']
        f.check(len(lineage) == 3, 'history count')
        with pack.member(prefix+'actions/trajectories.npy'):
            pass
        for item in lineage:
            base = prefix + item['observation_path'] + '/'
            with pack.member(base+'calibration.json'):
                pass
            for name in ('depth', 'valid_mask'):
                path = base + name + '/frames.npy'
                with pack.member(path) as stream:
                    checked.append((path, stream.seek(0, 2)))
    f.check(len(set(p for p, _ in checked)) == 78, 'observation roster')
    return dict(files=len(checked), depth_mask_bytes_hashed=sum(n for _, n in checked),
                lineage=13, trajectories=13, calibration=39)


def buy(depth, mask, patch, k, basis, movement):
    """Only these two indexed accesses are paid. Neither includes a center."""
    f.check(0 <= patch < f.PATCHES, 'ticket address')
    y, x = divmod(patch, 52)
    iy, ix = 12*y + DY, 12*x + DX
    raw = depth[FRAME, iy, ix]
    valid = mask[FRAME, iy, ix]
    f.check(raw.shape == valid.shape == (FEE,) and raw.dtype.kind == 'f'
            and valid.dtype == bool and np.isfinite(raw).all() and (raw >= 0).all()
            and np.array_equal(raw > 0, valid), 'paid depth validity')
    directions = f.rays(ix, iy, k, basis)
    conflict = f.projected(raw.astype(float), directions, movement[None])[0]
    return dict(frame=FRAME, fee=FEE, valid=i3.count(valid), depth_bytes=raw.nbytes,
                mask_bytes=valid.nbytes, hit=int(conflict.any()), conflict_pixels=i3.count(conflict),
                payload_sha256=hashlib.sha256(raw.tobytes()+valid.tobytes()).hexdigest())


def read_paid(root, plans, centers, k, actions):
    rows = []
    for h, (folder, kin, end) in enumerate(f.requests(root)):
        f.check(np.array_equal(kin, k[h]) and np.allclose(end, actions[h], rtol=0., atol=1.e-9),
                'camera or movement mismatch')
        depth, mask = [np.load(folder/name/'frames.npy', allow_pickle=False, mmap_mode='r')
                       for name in ('depth', 'valid_mask')]
        f.check(depth.shape == mask.shape == (49, 360, 624) and mask.dtype == bool,
                'raw frame shape')
        # The common public centers are not charged again. This is an alignment check.
        z = depth[f.FRAMES, 6::12, 6::12].reshape(3, -1)
        valid = mask[f.FRAMES, 6::12, 6::12].reshape(3, -1)
        f.check(np.array_equal(z, centers[h]) and np.array_equal(valid, z > 0), 'public center')
        basis = f.motion_basis(actions[h])
        motions = end @ basis
        for p in plans:
            if p['h'] == h:
                result = buy(depth, mask, p['patch'], kin, basis, motions[p['d']])
                rows.append(dict(**p, **result))
    f.check(len(rows) == len(plans) and all(all(row[key] == val for key, val in plan.items())
            for row, plan in zip(rows, plans, strict=True)), 'payment order')
    return rows


def verify_review(old, rows):
    """Compare I3 physical receipts only after the I6 measurement ledger is closed."""
    f.check(digest(old/'done.json') == REVIEW, 'I3 receipt')
    proof = json.loads((old/'done.json').read_bytes())
    f.check(proof['files']['plans.csv'] == PLANS and all(
        digest(old/name) == pin for name, pin in proof['files'].items()), 'I3 ledger integrity')
    with (old/'receipts.csv').open(newline='') as src:
        original = [row for row in csv.DictReader(src) if row['method'] == 'geometry']
    current = [row for row in rows if row['method'] == 'geometry']
    for before, after in zip(original, current, strict=True):
        f.check(all(int(before[k]) == after[k] for k in
                    ('h', 'd', 'patch', 'a', 'b', 'center', 'hit', 'conflict_pixels'))
                and int(before['fee']) == i3.FEE == 3*after['fee'], 'I3 projection mismatch')
    return proof


def last_tables(target):
    """Paid labels exist only on frame 48. Keep the I3 free-center universe."""
    keys = ('source', 'static', 'future')
    limited = {}
    for key in keys:
        labels = target[key+'_noncenter']
        limited[key+'_noncenter'] = labels[labels[:, 2] == FRAME]
        limited[key+'_center'] = target[key+'_center']
    return {k: v for k, v in f.annotations(limited).items() if k in ('sync', 'source', 'static')}


def summarize(rows, a, b, center, y, contact):
    h, d = np.where(a ^ b)
    f.check([(r['h'], r['d']) for r in rows] == list(zip(h, d, strict=True)), 'ticket census')
    signals = {}
    for key in ('hit', 'sync', 'source', 'static', 'sync_added', 'source_added', 'static_added'):
        field = np.zeros_like(a)
        field[h, d] = [r[key] for r in rows]
        signals[key] = field
    hit = signals['hit']
    new = hit & ~center
    advisory = i3.shadow(a, b, center, hit)
    signals['new_projection'] = new
    signals['no_projection'] = (a ^ b) & ~center & ~hit
    annotated = signals['source'] | signals['static'] | signals['sync']
    signals['annotated'] = annotated
    signals['hit_and_annotated'] = hit & annotated
    signals['annotated_without_hit'] = annotated & ~hit
    signals['new_projection_and_annotated'] = new & annotated
    signals['new_projection_without_annotation'] = new & ~annotated
    signals['hit_and_sync'] = hit & signals['sync']
    events = {k: i3.split(v, y, contact) for k, v in signals.items()}
    fees = {k: sum(row[k] for row in rows) for k in ('depth_bytes', 'mask_bytes', 'valid')}
    fees['payload_bytes'] = fees['depth_bytes'] + fees['mask_bytes']
    shadow_center = i3.shadow(a, b, center, np.zeros_like(a))
    result = dict(tickets=len(rows), extra_depth=len(rows)*FEE, **fees,
                  empty=sum(r['valid'] == 0 for r in rows),
                  partial=sum(0 < r['valid'] < FEE for r in rows),
                  events=events, shadow=i3.warnings(advisory, y, contact),
                  shadow_vs_center=i3.paired(shadow_center, advisory, y, contact),
                  shadow_vs_a=i3.paired(a, advisory, y, contact),
                  shadow_vs_b=i3.paired(b, advisory, y, contact),
                  parents=[dict(group=i, new_projection=i3.split(new[s], y[s], contact[s]),
                                sync=i3.count(signals['sync'][s]),
                                shadow=i3.warnings(advisory[s], y[s], contact[s]))
                           for i in range(13) for s in (slice(3*i, 3*i+3),)])
    return result, dict(**signals, shadow=advisory)


def score(rows, a, b, center, target, bank, previous):
    f.check(digest(target) == i3.TARGET and digest(bank) == i3.REPLIES, 'scoring inputs')
    with np.load(target, allow_pickle=False) as data:
        y, contact, tables = data['y'], data['contact'], last_tables(data)
    with np.load(bank, allow_pickle=False) as data:
        all_hits = data['hit']
        f.check(np.array_equal(data['center'], center), 'center projection')
    disputed = a ^ b
    f.check(i3.split(disputed, y, contact) == previous['strata']['disputed']
            and i3.split(disputed & center, y, contact) == previous['strata']['disputed_center'],
            'disputed population')
    all_fields = {'hit': all_hits}
    all_fields.update({k: t['noncenter'] for k, t in tables.items()})
    opportunities = {k: i3.split(disputed & grid.any(-1), y, contact)
                     for k, grid in all_fields.items()}
    opportunities['new_projection'] = i3.split(disputed & ~center & all_hits.any(-1), y, contact)
    for k in ('hit', 'new_projection', 'sync'):
        f.check(opportunities[k] == previous['offline_any_address'][k], 'upper bound drift')
    private = []
    for row in rows:
        h, d, p = row['h'], row['d'], row['patch']
        f.check(row['hit'] == all_hits[h, d, p], 'frozen physical reply')
        labels = {}
        for key, table in tables.items():
            labels[key] = int(table['noncenter'][h, d, p])
            labels[key+'_added'] = int(labels[key] and not table['center'][h, d].any())
        private.append(dict(**row, **labels, danger=int(y[h, d]), contact=int(contact[h, d]),
                            shadow=int(row['center'] or row['hit'])))
    arms, signals, changes = {}, {}, {}
    geo = [r for r in private if r['method'] == 'geometry']
    for name in METHODS:
        chosen = [r for r in private if r['method'] == name]
        arms[name], signals[name] = summarize(chosen, a, b, center, y, contact)
        if name != 'geometry':
            change = {k: i3.paired(signals['geometry'][k], signals[name][k], y, contact)
                      for k in ('hit', 'new_projection', 'sync', 'source', 'static',
                                'hit_and_annotated', 'shadow')}
            change['different_address'] = sum(x['patch'] != z['patch']
                                              for x, z in zip(geo, chosen, strict=True))
            changes[name] = change
    old, now = previous['methods']['geometry'], arms['geometry']
    f.check(now['shadow'] == old['shadow'] and all(now['events'][k] == old['events'][k]
            for k in ('hit', 'new_projection', 'sync')) and old['extra_depth'] == 3*now['extra_depth'],
            'three-frame geometry comparison')
    return private, dict(census=i3.split(np.ones_like(y), y, contact),
                         disputed=i3.split(disputed, y, contact),
                         center=i3.split(disputed & center, y, contact),
                         offline_any_address=opportunities, methods=arms, vs_geometry=changes,
                         matched_i3=dict(tickets=len(geo), depth_before=old['extra_depth'],
                                         depth_after=now['extra_depth'],
                                         before_payload_bytes=3*now['payload_bytes'],
                                         after_payload_bytes=now['payload_bytes'],
                                         same_projection=True, same_shadow=True),
                         decision=None, execution=None)


def main(out, root, public, target, updated, mapped, labels, review):
    pred, learned = updated/'pred.npz', mapped/'learned.npz'
    f.check(digest(public) == i3.PUBLIC and digest(pred) == i3.PRED and digest(learned) == i3.G4,
            'frozen forecasts')
    with np.load(public, allow_pickle=False) as data:
        z = data['z'][:, f.FRAMES].reshape(39, 3, -1).astype(float)
        k, action = data['k'], data['action']
    risk, site, point, reply = predictions(learned)
    with np.load(pred, allow_pickle=False) as data:
        a, b = data['free'] >= .5, data['static_free'] >= .5
        f.check(np.array_equal(risk, data['g4']) and i3.count(a ^ b) == 46, 'H5 forecast alignment')
    center, old_plan = i3.plan(z, k, action, a, b, site, point)
    out.mkdir(parents=True, exist_ok=True)
    files = {}

    def save(name, records):
        f.csv_write(out/name, records)
        files[name] = digest(out/name)

    save('i3_plans.csv', old_plan)
    f.check(files['i3_plans.csv'] == PLANS, 'I3 plan reproduction')
    plans = schedule(old_plan, reply[..., CHANNELS.index('hit')])
    save('plans.csv', plans)
    audit = authenticate(root)
    receipts = read_paid(root, plans, z, k, action)
    save('receipts.csv', receipts)
    previous = verify_review(review, receipts)
    actions, report = score(receipts, a, b, center, target, labels/'replies.npz', previous)
    save('actions.csv', actions)
    f.check(all(digest(out/name) == pin for name, pin in files.items()), 'ledger drift')
    seal(out, **report, files=files, public=i3.PUBLIC, target=i3.TARGET, predictions=i3.PRED,
         g4=i3.G4, replies=i3.REPLIES, review=REVIEW, authentication=audit, fee=FEE, frames=[FRAME],
         scope='F3 training disagreements. One paid frame. Shared pre-existing centers 36, 42, 48.',
         cost='Logical source depth and bool mask bytes, including missing. Excludes headers and I/O.',
         proxy='Only frame 48 noncenters. Co-occurrence within a patch is not pixel identity.',
         limits='Projection is advisory only. No refutation, permission or physical execution.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
