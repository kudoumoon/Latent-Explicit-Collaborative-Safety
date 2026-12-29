"""C15-B. Offline, query-time retention of historical nominations at 12 x 12."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, PINS
from experiments.E4_67C11_value.screen import shifted
from experiments.E4_67C12_diagnosis.contrast import D3
from experiments.E4_67C13_applicability.interleave import mix, compare, metrics
from experiments.E4_67C14_relations import slate, transport

I1 = 'f15b42139c422a8641e5ea32225f521dba9801d5ec3c634abb5ab814d8b76fef'
D1 = '91be2ab8ef60468a3fe9b4628b1db44ed2de8b7ac3029bcded24faf7724c9a48'
D2 = 'dd09e07a16b15a6c9cf1e316f7d7a1346a624882ed8ce08053bb84f9f614e52e'
PARENTS = dict(slate=I1, old=slate.G1, writer=slate.nom.B4, bridge=D3, rank=D1)
GEO = 'near__reveal'
SEEDS = ('1051', '2027')
RISK = ('H', 'geo', 'base')
CELLS = slate.mv.CELLS
SLOTS = 12
K = 12
WIDTH = SLOTS*K
EVIDENCE = ('valid', 'patch_valid', 'in_view', 'has_score')
ANCHORS = ('unalerted_H', 'unalerted_H_available', 'BLOCK')


def regions(ids):
    """2 x 2 historical image cells. No depth/identity inference from equality."""
    row, col = np.divmod(ids % CELLS, 52)
    return (row//2)*26 + col//2


def retain(left, right, valid, patch, *, protect=True, diversify=True):
    """Allocate each slot from the two nominations using the recipient's support."""
    n = len(left)
    slate.validate(dict(left=left, right=right), n)
    require(valid.dtype == patch.dtype == bool and patch.shape == valid.shape == (n, SLOTS*CELLS)
            and not (patch & ~valid).any(), 'invalid support')
    pool = np.stack((left, right), -1).reshape(n, SLOTS, 2*K)
    plan = np.empty_like(pool[:, :, :K])
    recent = np.full((n, K), -1, int)
    rank = np.arange(2*K)
    earlier = rank[:, None] > rank[None, :]
    for slot in reversed(range(SLOTS)):
        ids = pool[:, slot]
        fresh = ~((ids[:, :, None] == ids[:, None, :]) & earlier).any(-1)
        ok = np.take_along_axis(valid, ids, axis=1)
        measured = fresh & ok
        unsupported = measured & ~np.take_along_axis(patch, ids, axis=1)
        reserved = protect & unsupported & (unsupported.cumsum(1) == 1)
        priority = np.where(reserved, -1, rank)
        tile = regions(ids)
        same = tile[:, :, None] == tile[:, None, :]
        prior = priority[:, :, None] > priority[:, None, :]
        repeat = (same & prior & measured[:, None, :]).sum(-1)
        repeat += (tile[:, :, None] == recent[:, None, :]).sum(-1)
        order = np.lexsort((priority, repeat * diversify, ~reserved, ~ok, ~fresh))
        keep = np.take_along_axis(ids, order[:, :K], axis=1)
        plan[:, slot] = keep
        recent = np.where(np.take_along_axis(valid, keep, axis=1), regions(keep), -1)
        first = ids[np.arange(n), reserved.argmax(1)]
        require((~reserved.any(1) | (keep[:, 0] == first)).all(), 'reservation')
    result = plan.reshape(n, WIDTH)
    slate.validate(dict(index=result), n)
    return result


def roster_check(r):
    g, s, a = (r[k] for k in ('groups', 'scenes', 'actions'))
    require(g.shape == (30, 3) and g.dtype.kind in 'iu'
            and np.array_equal(np.sort(g.ravel()), np.arange(90))
            and s.shape == (90,) and len(np.unique(s)) == 22 and (s[g] == s[g[:, :1]]).all()
            and a.shape == (90, 34, 3) and np.isfinite(a).all() and (a[g] == a[g[:, :1]]).all(),
            'D3 roster')
    expected = np.stack([shifted(np.arange(90), g, step) for step in (1, 2)])
    require(np.array_equal(expected, r['donors']), 'D3 donors')


def load_sources(i1, old, bridge, rank):
    sm, gm = check(i1, I1), check(old, slate.G1)
    bm, rm = check(bridge, D3), check(rank, D1)
    require(sm['old'] == slate.G1 and sm['prep'] == gm['prep'] == PINS['prep1']
            and gm['writer'] == bm['writer'] == slate.nom.B4
            and gm['screen'] == bm['screen'] == slate.nom.B3 and rm['targets'] == transport.A,
            'I1, G1, B4, D3 or D1 provenance')
    plans = _npz(i1/'plans.npz', sm['plans'], sm['methods'])
    data = _npz(i1/'evidence.npz', sm['evidence'], slate.FIELDS)
    frozen = _npz(old/'selected.npz', gm['selected'], gm['methods'])
    rebuilt, counts = slate.extend(frozen, data)
    require(counts == sm['counts'] and set(plans) == set(rebuilt)
            and all(np.array_equal(x, plans[k]) for k, x in rebuilt.items()), 'I1 replay')
    evidence = {k: data[k] for k in EVIDENCE[:-1]}
    evidence['has_score'] = data['score'] > 0
    require(all(x.dtype == bool and x.shape == (90, SLOTS*CELLS) for x in evidence.values())
            and not (data['in_view'] & ~data['valid']).any()
            and not (data['patch_valid'] & ~data['in_view']).any()
            and not (evidence['has_score'] & ~data['patch_valid']).any(), 'I1 support')
    r = _npz(bridge/'roster.npz', bm['roster'], ('actions', 'groups', 'scenes', 'donors'))
    roster_check(r)
    x = _npz(rank/'scores.npz', rm['data'], ('ids', 'actions', 'rank', 'risk'))
    names, z = rm['risk_names'], x['risk']
    require(np.array_equal(x['actions'], r['actions']) and np.array_equal(x['ids'], plans['near_reveal'])
            and len(names) == len(set(names)) and set(RISK) <= set(names)
            and z.dtype == np.float64 and z.shape == (len(names), 90, 34) and np.isfinite(z).all(),
            'D1 registration or logits')
    return plans, evidence, r, {k: z[names.index(k)] for k in RISK}


def schedules(original, evidence, donors):
    """Borrow only H addresses in the two diagnostic schedules per seed."""
    plans = dict(original)
    pairs = {}
    for seed in SEEDS:
        for j, donor in enumerate(donors, 1):
            plans[f'peer{j}_H_{seed}'] = original['H_'+seed][donor]
    sources = dict(geo='both_spread')
    for seed in SEEDS:
        for kind in ('H', 'shift_H', 'peer1_H', 'peer2_H', 'ray', 'rgb', 'Z', 'global_H'):
            key = kind+'_'+seed
            sources[key] = key
    for tag, source in sources.items():
        left, right = original[GEO], plans[source]
        plans['mix_'+tag] = mix(left, right)[0]
        modes = dict(index=(True, True))
        if tag == 'geo' or tag.startswith('H_'):
            modes.update(reserve=(True, False), spread_only=(False, True))
        for mode, (protect, diversify) in modes.items():
            plans[mode+'_'+tag] = retain(left, right, evidence['valid'], evidence['patch_valid'],
                                        protect=protect, diversify=diversify)
        for mode in ('mix', *modes):
            pairs[mode+'_'+tag] = source
    slate.validate(plans, len(donors[0]))
    return plans, pairs


def contains(plan, source):
    """Membership in another 12-per-slot address list."""
    ids = plan.reshape(-1, K)
    other = source.reshape(-1, K)
    return (ids[:, :, None] == other[:, None, :]).any(-1).reshape(plan.shape)


def inventory(plans, pairs, evidence):
    result = {}
    for name, ids in plans.items():
        valid, patch, view = [np.take_along_axis(evidence[k], ids, 1) for k in EVIDENCE[:3]]
        grid = regions(ids).reshape(-1, SLOTS, K)
        occupied = valid.reshape(grid.shape)
        earlier = np.tri(K, k=-1, dtype=bool)
        same = (grid[..., None] == grid[:, :, None, :]) & occupied[:, :, None, :]
        adjacent = grid[:, :-1, :, None] == grid[:, 1:, None, :]
        row = dict(selected=ids.size, address_bytes_per_history=ids[0].nbytes,
                   invalid=int((~valid).sum()), no_patch=int((valid & ~patch).sum()),
                   outside=int((valid & ~view).sum()),
                   repeated_in_slot=int((occupied & (same & earlier).any(-1)).sum()),
                   repeated_next_slot=int((occupied[:, :-1] &
                                           (adjacent & occupied[:, 1:, None]).any(-1)).sum()))
        if name in pairs:
            geo, aux = plans[GEO], plans[pairs[name]]
            common = contains(geo, aux)
            g, a = contains(ids, geo), contains(ids, aux)
            require((g | a).all(), 'index outside pool')
            row.update(second=pairs[name], offered=2*ids.size, repeated_address=int(common.sum()),
                       discarded=int((~common).sum()), only_geo=int((~a).sum()),
                       only_second=int((~g).sum()), both=int((g & a).sum()))
        result[name] = row
    return result


def save(out, meta, summary, arrays):
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    dump(out/'done.json', dict(**meta, script=digest(Path(__file__)),
                               private=digest(out/'private.npz'), summary=dump(out/'summary.json', summary)))


def predict(out, i1, old, bridge, rank):
    original, evidence, roster, risk = load_sources(i1, old, bridge, rank)
    plans, pairs = schedules(original, evidence, roster['donors'])
    summary = dict(budget=dict(histories=90, candidates=34, slots=SLOTS, each=K, total=WIDTH),
                   methods=inventory(plans, pairs, evidence),
                   risk={k: int((z >= 0).sum()) for k, z in risk.items()})
    arrays = dict(**roster, **evidence, **{'logit__'+k: v for k, v in risk.items()},
                  **{'plan__'+k: v for k, v in plans.items()})
    meta = dict(stage='predict', parents=PARENTS, methods=sorted(plans), pairs=pairs)
    save(out, meta, summary, arrays)


def load_seal(prediction, pin):
    m = check(prediction, pin)
    require(m['stage'] == 'predict' and m['parents'] == PARENTS
            and m['script'] == digest(Path(__file__))
            and m['summary'] == digest(prediction/'summary.json'), 'B1 seal')
    fields = ['groups', 'scenes', 'actions', 'donors', *EVIDENCE]
    fields += ['plan__'+k for k in m['methods']] + ['logit__'+k for k in RISK]
    b = _npz(prediction/'private.npz', m['private'], fields)
    roster_check(b)
    plans = {k: b['plan__'+k] for k in m['methods']}
    slate.validate(plans, 90)
    return b, plans, m['pairs']


def truth(target, outcomes, b, plans):
    from experiments.E4_67C14_relations import outcomes as d, overlap, targets

    a, o = check(target, transport.A), check(outcomes, D2)
    require(o['target'] == transport.A and o['forecast'] == D1 and o['old'] == slate.G1
            and o['bridge'] == D3 and a['prep'] == PINS['prep1'], 'evaluation inputs')
    y = _npz(target/'dev.npz', a['dev']['data'], targets.FIELDS)
    fields = ['ids', 'proof', 'roles', 'ix', 'unit', 'scene', 'mask__BLOCK', 'mask__available',
              'mask__matched', 'mask__absent', 'mask__matched_missing']
    x = overlap.private(outcomes, o, fields+['logit__'+k for k in RISK])
    for k in RISK:
        z = x['logit__'+k]
        require(z.dtype == np.float64 and np.array_equal(z, b['logit__'+k]), 'risk replay '+k)
    history = x['ix'][:, :, 0]//34
    require(set(map(tuple, np.sort(history, axis=1))) ==
            set(map(tuple, np.sort(b['groups'], axis=1))), 'group registration')
    require(np.array_equal(overlap.partition(b['scenes'][history.ravel()]),
                           overlap.partition(np.repeat(x['scene'], 3)))
            and np.array_equal(x['unit'][history], np.broadcast_to(
                np.arange(90).reshape(30, 3, 1), x['ix'].shape)), 'unit registration')
    roles, sampled = d.proof_masks(y['proof'], y['role'], plans['near_reveal'])
    require(np.array_equal(b['valid'], y['valid']) and np.array_equal(x['ids'], plans['near_reveal'])
            and np.array_equal(x['roles'], roles) and np.array_equal(sampled, x['proof']),
            'C14 proof registration')
    proof = np.unpackbits(y['proof'], axis=-1).astype(bool)
    require(proof.shape == (90, 34, 18720) and not (proof & ~b['valid'][:, None]).any(),
            'C14 proof domain')
    return x, proof


def strata(x, proof, b):
    block = x['mask__BLOCK']
    available = proof.any(-1) & block
    miss = block & (x['logit__H'] < 0)
    use = dict(unalerted_H=miss, unalerted_H_available=miss & available, BLOCK=block,
               available=available, missing=x['mask__absent'], matched=x['mask__matched'],
               matched_missing=x['mask__matched_missing'], primary=block & x['roles'][0],
               secondary=block & x['roles'][1], unalerted_geo=block & (x['logit__geo'] < 0),
               unalerted_base=block & (x['logit__base'] < 0),
               no_positive=available & ~(proof & b['has_score'][:, None]).any(-1),
               no_patch=available & ~(proof & b['patch_valid'][:, None]).any(-1))
    use['unalerted_H_no_positive'] = miss & use['no_positive']
    use['unalerted_H_no_patch'] = miss & use['no_patch']
    require(all(not (v & ~block).any() for v in use.values())
            and not (use['no_patch'] & ~use['no_positive']).any()
            and np.array_equal(available, x['mask__available']), 'evaluation strata')
    return use


def evidence_counts(proof, ids):
    """Candidate-address exposure, slot multiplicity and early/middle/late support."""
    pick = np.take_along_axis(proof, ids[:, None], 2)
    slots = pick.reshape(*pick.shape[:2], SLOTS, K).any(-1)
    bands = slots.reshape(*slots.shape[:2], 3, 4).any(-1)
    return pick.sum(-1), slots.sum(-1), bands


def redundancy(mask, cells, slots, bands):
    yes = mask & (cells > 0)
    count = int(yes.sum())
    return dict(hits=count, addresses=int(cells[mask].sum()), excess=int(cells[mask].sum())-count,
                single_address=int((mask & (cells == 1)).sum()),
                within_slot_extra=int((cells[mask]-slots[mask]).sum()),
                multiple_slots=int((mask & (slots > 1)).sum()),
                multiple_bands=int((mask & (bands.sum(-1) > 1)).sum()),
                only_by_band=(bands[mask & (bands.sum(-1) == 1)]).sum(0).tolist())


def complement(mask, geo, other, selected, common):
    """Separate source-exclusive opportunities from two sources hitting different cells."""
    require(not (selected & ~(geo | other)).any() and not (common & ~(geo & other)).any(),
            'source bound')
    result = {}
    for k, scope in dict(only_geo=geo & ~other, only_second=other & ~geo, shared_address=common,
                         both_disjoint=geo & other & ~common, union=geo | other).items():
        result[k] = dict(available=int((mask & scope).sum()), kept=int((mask & scope & selected).sum()))
    return result


def references(seed):
    return (GEO, 'near_reveal', 'mix_geo', 'index_geo', 'H_'+seed, 'mix_H_'+seed,
            'spread_only_H_'+seed, 'reserve_H_'+seed,
            *('index_'+m+'_'+seed for m in ('shift_H', 'peer1_H', 'peer2_H', 'ray', 'rgb',
                                           'Z', 'global_H')))


def evaluate(plans, pairs, proof, use, unit, scene):
    hits, private = {'grid': proof.any(-1)}, {}
    repeat = {k: {} for k in ANCHORS}
    for k, ids in plans.items():
        cells, slots, bands = evidence_counts(proof, ids)
        hits[k] = cells > 0
        private['count__'+k] = cells
        private['slots__'+k] = slots
        private['bands__'+k] = bands
        for label in ANCHORS:
            repeat[label][k] = redundancy(use[label], cells, slots, bands)
    coverage, paired, source = {}, {}, {}
    left = np.take_along_axis(proof, plans[GEO][:, None], 2)
    common = {aux: (left & contains(plans[GEO], plans[aux])[:, None]).any(-1)
              for aux in sorted(set(pairs.values()))}
    for label, mask in use.items():
        coverage[label] = {k: metrics(v, mask, unit, scene) for k, v in hits.items()}
        paired[label] = {}
        for seed in SEEDS:
            name = 'index_H_'+seed
            paired[label][name] = {ref: compare(hits[name], hits[ref], mask, unit, scene)
                                   for ref in references(seed)}
        if label in ANCHORS:
            source[label] = {name: complement(mask, hits[GEO], hits[aux], hits[name], common[aux])
                             for name, aux in pairs.items()}
    private.update({'scope__'+k: v for k, v in use.items()})
    private.update({'common__'+k: v for k, v in common.items()})
    summary = dict(population={k: int(v.sum()) for k, v in use.items()}, coverage=coverage,
                   paired=paired, redundancy=repeat, complement=source)
    return summary, private


def score(out, prediction, pin, target, outcomes):
    b, plans, pairs = load_seal(prediction, pin)
    x, proof = truth(target, outcomes, b, plans)
    use = strata(x, proof, b)
    expected = dict(BLOCK=228, available=130, missing=86, matched=111, matched_missing=50,
                    primary=103, secondary=27, no_positive=36, no_patch=25, unalerted_H=156)
    require(all(use[k].sum() == v for k, v in expected.items()), 'C14 totals')
    summary, raw = evaluate(plans, pairs, proof, use, x['unit'], x['scene'])
    baseline = {GEO: 105, 'near_reveal': 91, 'H_1051': 104, 'H_2027': 113}
    require(all(summary['coverage']['BLOCK'][k]['hits'] == v for k, v in baseline.items()),
            'I2 anchor totals')
    raw.update(unit=x['unit'], scene=x['scene'])
    meta = dict(stage='score', prediction=pin, target=transport.A, outcomes=D2)
    save(out, meta, summary, raw)


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    if mode == 'predict':
        predict(*map(Path, args))
    elif mode == 'score':
        dest, prediction, pin, targets, outcomes = args
        score(Path(dest), Path(prediction), pin, Path(targets), Path(outcomes))
    else:
        raise ValueError('expected predict or score')
