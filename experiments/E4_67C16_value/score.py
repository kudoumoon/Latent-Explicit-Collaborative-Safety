"""C16-C2. Score frozen candidate queues, four-address lookups and physical replies."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C14_relations import overlap, targets, transport
from . import decision as d

LABELS = ('BLOCK', 'FREE', 'CONTACT', 'navigation', 'STOP')
REF = ('X', 'joint_geo')
PRIMARY = ('H', 'joint_H')
LEVELS = (1, 4, 33)
PIN = '13e6cbbcd2f7b165c71a58b771bc4f675ccf230eda59cb44295b92e5dc62e748'


def inputs(blind, pin, audit, target):
    b = check(blind, pin)
    require(b['stage'] == 'blind' and b['script'] == digest(d.__file__)
            and b['observations'] == digest(d.o.__file__)
            and b['fit'] == d.FIT and b['model'] == d.MODEL and b['control'] == d.CONTROL,
            'blind protocol')
    replies = ('now', 'all_current')
    f = _npz(blind/'requests.npz', b['requests'], set(d.FIELDS)-set(replies))
    f.update(_npz(blind/'replies.npz', b['replies'], replies))
    z = overlap.private(audit, check(audit, PIN), [
        'v3', 'label', 'group', 'scene', 'actions', 'grid_proxy', 'scope__miss_all44_absent',
        'scope__grid', 'pc_addresses', 'pc_bits', *('logit__'+k for k in d.NAMES)])
    x = _npz(target/'dev.npz', check(target, transport.A)['dev']['data'], targets.FIELDS)
    full = np.unpackbits(x['proof'], axis=-1).astype(bool)
    p, risks = b['plans'], b['risks']
    require(np.array_equal(f['actions'], z['actions']) and np.array_equal(z['v3'] == 'REJECT',
            f['reject']) and np.array_equal(f['id'][p.index('add_part_H')], z['pc_addresses'])
            and np.array_equal(full.any(-1) & (z['label'] == 'BLOCK'), z['scope__grid'])
            and all(np.array_equal(f['logit'][risks.index(k)], z['logit__'+k]) for k in d.NAMES),
            'evaluation order')
    ids = f['id']
    require(ids.shape == (len(p), 90, 34, d.K) and (ids >= 0).all() and (ids < 18720).all()
            and (np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all(), 'address selection')
    bits = np.take_along_axis(full[None], ids, -1)
    require(np.array_equal(bits[p.index('add_part_H')], z['pc_bits']), 'P+C replication')
    return p, risks, f, z, bits


def queues(order, can, k):
    take = (order < k) & can
    require(np.all(take.sum(-1) == np.minimum(k, can.sum(-1))), 'unequal allocations')
    return take


def unique_cost(tiles, query):
    selected = np.where(query[..., None], tiles, -1)
    return sum(len(np.unique(t[t >= 0])) for t in selected)


def paired(a, b, scene, eligible):
    """All-scene counts, plus conditional paired macro effect over eligible scenes."""
    plus = (a & ~b & eligible).sum(1)
    minus = (~a & b & eligible).sum(1)
    count = np.bincount(scene, weights=eligible.sum(1), minlength=22)
    delta = np.bincount(scene, weights=plus-minus, minlength=22)
    rates = delta[count > 0]/count[count > 0]
    leave = (rates.sum()-rates)/(len(rates)-1) if len(rates) > 1 else None
    return dict(gain=int(plus.sum()), loss=int(minus.sum()), scene=delta.astype(int).tolist(),
                scenes=len(rates), macro=float(rates.mean()) if len(rates) else None,
                leave=[float(leave.min()), float(leave.max())] if leave is not None else None)


def cutoff_ties(logits, can, k):
    if k == can.shape[-1]-1:
        return 0
    s = np.sort(np.where(can, -logits, np.inf), axis=-1)
    return int(((s[:, k-1] == s[:, k]) & (can.sum(1) > k)).sum())


def report(plans, risks, f, z, bits):
    masks = {k: z['label'] == k for k in LABELS}
    reject = f['reject']
    can = ~reject & ~masks['STOP']
    danger = masks['BLOCK'] & can
    silent = z['scope__miss_all44_absent']
    require(np.array_equal(f['order'], d.triage(f['logit'], can))
            and danger.sum() == 86 and silent.sum() == 73 and not (silent & ~danger).any()
            and can.sum() == 2348, 'action masks')
    masks.update(silent=silent, ticket=f['ticket'], ticket_danger=f['ticket'] & masks['BLOCK'],
                 grid=z['scope__grid'])
    require(f['ticket'].sum() == 723 and (f['ticket'] & danger).sum() == 14
            and (f['ticket'] & reject & masks['BLOCK']).sum() == 34, 'support ticket')
    scene = z['scene']
    full = f['all_current']
    hit = f['now'].any(-1)
    proof = bits.any(-1)
    forecast = f['vote'].any(-1)
    same = (bits & f['vote']).any(-1)
    joint = (bits & f['now']).any(-1)
    require(not (hit & ~full).any() and not (f['now'] & (f['tiles'] < 0)).any(), 'verification')
    groups = {}
    for name, mask in masks.items():
        groups[name] = dict(n=int(mask.sum()), reject=int((reject & mask).sum()),
                            can=int((can & mask).sum()), exhaustive=int((full & can & mask).sum()))
    # No post-selection tuning. Fixed factorial and all retrieval methods at identical budgets.
    short = ('BLOCK', 'FREE', 'CONTACT', 'navigation', 'silent', 'ticket_danger')
    priors, table, comparisons, selection, verdict = {}, {}, {}, [], []
    pilots = [REF, PRIMARY, ('X', 'joint_H'), ('H', 'joint_geo'), ('Z', 'joint_Z'),
              ('rgb', 'joint_rgb'), ('shift', 'joint_shift'), ('shuffle', 'joint_shuffle'),
              ('H', 'joint_rotate'), ('dual_motion', 'index_geo'), ('G', 'index_geo'),
              ('H', 'index_H_1051'), ('H', 'index_H_2027'), ('H', 'index_peer1_H_1051')]
    for k in LEVELS:
        q = queues(f['order'], can, k)
        rule = d.decide(reject, q[:, None], hit)
        changed = rule & ~reject
        selection.append(q)
        verdict.append(rule)
        for ir, name in enumerate(risks):
            take = q[ir]
            priors[f'{k}/{name}'] = dict(
                count=int(take.sum()), ties=cutoff_ties(f['logit'][ir], can, k),
                **{g: int((take & mask).sum()) for g, mask in masks.items()},
                by_scene=np.bincount(scene, weights=(take & danger).sum(1), minlength=22)
                .astype(int).tolist())
            for j, plan in enumerate(plans):
                read = f['tiles'][j]
                result = dict(read=int((read[take] >= 0).sum()), distinct=unique_cost(read, take))
                for g in short:
                    mask = take & masks[g]
                    result[g] = [int((mask & v[j]).sum()) for v in
                                 (proof, forecast, same, hit, joint)]
                table[f'{k}/{name}/{plan}'] = result
                require(np.array_equal(changed[ir, j], take & hit[j]), 'decision mechanism')

        def outcomes(pair):
            i, j = risks.index(pair[0]), plans.index(pair[1])
            return dict(selected=(q[i], danger), proof=(q[i] & proof[j], danger),
                        cv=(q[i] & forecast[j], danger), aligned=(q[i] & same[j], danger),
                        blocked=(changed[i, j], danger), harm=(changed[i, j], masks['FREE'] & can),
                        contacts=(changed[i, j], masks['CONTACT'] & can))
        for method in pilots:
            if method == PRIMARY:
                continue
            base = outcomes(method)
            comparisons['/'.join([str(k), *method])] = {
                name: paired(a, base[name][0], scene, eligible)
                for name, (a, eligible) in outcomes(PRIMARY).items()}
    return (dict(strata=groups, queue=priors, combined=table, versus=comparisons,
                 columns=['address_proof', 'cv_alert', 'same_address_cv_and_proof',
                          'added_static_rejection', 'same_address_static_and_proof']),
            dict(chosen=np.stack(selection), reject=np.stack(verdict), hit=hit,
                 proof=bits, forecast=forecast, aligned=same, joint=joint))


def main(out, blind, pin, audit, target):
    plans, risks, f, z, bits = inputs(blind, pin, audit, target)
    summary, arrays = report(plans, risks, f, z, bits)
    private = d.save(out/'private.npz', dict(**arrays, levels=np.array(LEVELS), plans=np.array(plans),
                                            risks=np.array(risks), scene=z['scene'], label=z['label']))
    dump(out/'done.json', dict(script=digest(__file__), blind=pin, gaps=PIN, target=transport.A,
                               private=private, summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *map(Path, sys.argv[4:]))
