"""C17-G. Old support sets define an optional retrieval proposal, never a new veto."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C16_value import controlled as d
from . import feedback as fb, intent, mechanism as m, replay

PARENT = 'd393f1434069b124a4470585e36217dd81587f4c7ba68d94345bbd7336fc277f'
METHODS = ('H', 'geometry', 'RGB', 'opposite')


def refresh(base, original, rank, proposal, old_reference):
    """Preserve an existing query even if a competing address has high saliency."""
    require(base.shape == original.shape == rank.shape == proposal.shape
            and original.dtype == bool and np.isin(base, d.OUTCOMES).all()
            and old_reference.shape == (*base.shape[:-1], 9)
            and ((old_reference >= 0) & (old_reference <= 1024)).all()
            and not (original & (base != 'PASS')).any()
            and all(np.issubdtype(v.dtype, np.integer) and ((v >= 0) & (v < 9)).all()
                    for v in (rank, proposal)), 'old reference and requests')
    novel = np.take_along_axis(old_reference, proposal, -1) == 0
    additional = ~original & (base == 'PASS') & novel
    return original | additional, np.where(additional, proposal, rank)


def propose(lead, base, old_reference, ids):
    """One C17-F lead. This optional policy only applies after registered re-observation."""
    require(lead.maintenance_candidate is not None and not lead.requires_new_observation
            and lead.anchor == int(ids[4]) and np.array_equal(ids, d.slate(ids[4]))
            and set(lead.ranking) == set(ids) and lead.maintenance_candidate in ids
            and lead.request == (base == 'PASS' and lead.retain), 'matched observation required')
    take, k = refresh(np.array([base]), np.array([lead.request]),
                      np.flatnonzero(ids == lead.tile), np.flatnonzero(ids == lead.maintenance_candidate),
                      old_reference)
    return int(ids[k[0]]) if take[0] else None


def plan(a, original, scheme):
    rank = original['rank']
    base, reference = a['base'], a['old'][..., -1]
    require((reference[..., 4] > 0).all(), 'anchor alignment')
    r = {}
    for key in METHODS:
        t, k = refresh(base, original['request'], rank, scheme[key+'_rank'], reference)
        require((~t | scheme[key+'_request']).all(), 'nested request')
        r[key+'_request'], r[key+'_rank'] = t, k
    return r


def analyze(a, original, scheme, updates, counts, truth, groups):
    base = a['base']
    passed, old = base == 'PASS', original['request']
    missed = passed & (truth == 'PENETRATION')
    proof = counts > 0
    initial = np.take_along_axis(proof, original['rank'][:, :, None], 2).squeeze(2)
    fixed = int((missed & old & initial).sum())
    report, verdicts = {}, {}
    for key in METHODS:
        request, rank = updates[key+'_request'], updates[key+'_rank']
        hit = np.take_along_axis(proof, rank[:, :, None], 2).squeeze(2)
        any_pick = np.take_along_axis(proof, scheme[key+'_rank'][:, :, None], 2).squeeze(2)
        final = fb.certify(base, request, hit, np.ones_like(hit))
        extra = request & ~old
        gained = extra & missed & hit
        novel = extra & (a['low'][..., -1].max(-1, keepdims=True) == 0)
        require(not (extra & original['alert']).any() and
                np.array_equal(hit[old], initial[old]), 'changed prior')
        report[key] = dict(queries=int(request.sum()), added=int(extra.sum()),
                           compared_to_centre=int(scheme[key+'_request'].sum()),
                           centre_extra_fixed=int((scheme[key+'_request'] & ~old & missed & any_pick).sum()),
                           no_coarse=int(novel.sum()), gained=np.argwhere(gained).tolist(),
                           extra_globally_uniform=float(extra.sum()*(~old & missed & any_pick).sum()
                                                        / (passed & ~old).sum()),
                           extra_stratified=replay.expectation(passed, old, request, missed & any_pick, groups),
                           extra_uniform_tile=float((missed*extra*proof.mean(2)).sum()),
                           by_group=[dict(added=int(extra[groups == g].sum()),
                                          gain=int(gained[groups == g].sum())) for g in np.unique(groups)],
                           **d.counts(truth, base, final))
        require(report[key]['fixed'] == fixed+gained.sum(), 'fixed conservation')
        verdicts[key] = final
    return report, verdicts


def main(out, parent, a1, c1, bank):
    folders = dict(A=a1, C=c1)
    meta = check(parent, PARENT)
    require(meta['parents'] == m.RECEIPTS and meta['bank'] == intent.BANK, 'F identities')
    stored = replay.load(parent, PARENT, 'requests')
    plans, context, data = {}, {}, {}
    for tag, folder in folders.items():
        a = replay.load(folder, m.RECEIPTS[tag], 'observed')
        original = {k: stored[tag+'_'+k] for k in ('rank', 'request', 'alert')}
        scheme = {k.removeprefix(tag+'_policy_'): v for k, v in stored.items()
                  if k.startswith(tag+'_policy_')}
        updates = plan(a, original, scheme)
        plans.update({tag+'_'+k: v for k, v in updates.items()})
        context[tag] = (a, original, scheme, updates)
    first = d.seal(out/'requests.npz', plans)
    replies = replay.load(parent, PARENT, 'replies')
    schedule = _npz(bank/'schedule.npz', check(bank, intent.BANK)['schedule'],
                    ('ids', 'axes', 'pose', 'signature', 'top', 'position'))
    require(np.array_equal(schedule['ids'], context['A'][0]['ids']), 'A index')
    second = d.seal(out/'replies.npz', replies)
    report = {}
    for tag, folder in folders.items():
        truth = replay.load(folder, m.RECEIPTS[tag], 'private', ('truth',))['truth']
        groups = np.arange(len(truth))//(28 if tag == 'A' else 30)
        report[tag], verdicts = analyze(*context[tag], replies[tag], truth, groups)
        data.update({tag+'_'+k: v for k, v in verdicts.items()})
    dump(out/'done.json', dict(parent=PARENT, requests=first, replies=second,
                               private=d.seal(out/'private.npz', data),
                               summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
