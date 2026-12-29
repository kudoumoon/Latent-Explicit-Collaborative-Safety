"""E4.68-E V11. One paid old depth tile, independent proxy replies across movements.

    python -B -m experiments.E4_68E_foresight.share OUT ROOT C68TRANS1_RUN cuda

The unit of cost is one (history, old slot, row, column). Slot s is the
zero-based index of the archived 4*(s+1) frame. A reply means the action's
own C2 depth count there was positive. Neither an absent mapping nor a zero
authorizes a physical decision. No historical point is inserted into memory.
"""
import csv
from pathlib import Path
import resource
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C24_reader import multi, native, train
from experiments.E4_67C7F_relations.predict import training_moves
from experiments.E4_68B_value import missing
from experiments.E4_68C_future import refine, transfer as c3
from wms.safemove import require
from . import share_net as net


BUDGETS = (1, 2, 4, 8)
PRIMARY = 4
FROZEN = ('H', 'geo')
READERS = (*FROZEN, *net.FITS, 'space')
FIXED = ('Hsingle', 'Hreuse', 'geosingle', 'georeuse')
ARMS = (*FIXED, *READERS, 'pH', 'pGeo', 'pH_site', 'pGeo_site', 'coverage', 'mass',
        'sharedStatic', 'sharedMax')


def pack(actions):
    return '|'.join(map(str, actions))


def fixed_plan(ids, risk, logits, budget):
    """Rank by C3 p, take the first occurrence of each proposed tile.

    Scan first nominations, then second nominations etc. only if still short.
    The action-only and all-mapped-action controls use identical paid tickets.
    """
    active = np.flatnonzero((ids >= 0).any(1))
    order = active[np.argsort(-risk[active], kind='stable')]
    columns = np.argsort(np.where(ids >= 0, -logits, np.inf), axis=1, kind='stable')
    plan = {}
    for rank, row in enumerate(columns[order].T, 1):
        for a, col in zip(order, row, strict=True):
            key = int(ids[a, col])
            if key >= 0:
                plan.setdefault(key, (int(a), rank))
            if len(plan) == budget:
                return list(plan.items())
    raise ValueError('insufficient unique nominated sites')


def tile_response(ids, proof):
    """An isolated history. No values are retrieved until a site is purchased."""
    spent = set()

    def buy(address, owner=None):
        require(address >= 0 and address not in spent, 'repeated or invalid address')
        rows, cols = np.where(ids == address)
        require(len(rows) and len(np.unique(rows)) == len(rows), 'absent or duplicate mapping')
        if owner is not None:
            require(owner in rows, 'owner has no mapping')
            keep = rows == owner
            rows, cols = rows[keep], cols[keep]
        spent.add(address)
        return rows, proof[rows, cols]

    return buy


def replay(ids, buy, arm, weights=None, plan=None, budget=max(BUDGETS)):
    """Act only on precomputed scores and the positive replies received so far.

    First-hit step 0 means no hit within budget. A non-hit retires the paid
    address only. Every other eligible vote of that action remains intact.
    """
    first = np.zeros(len(ids), dtype=int)
    seen = np.zeros((budget, len(ids)), bool)
    tickets = []
    valid = ids >= 0
    if arm in FIXED:
        require(plan is not None and len(plan) == budget, 'fixed tickets')
    else:
        require(arm in ARMS and weights.shape == ids.shape and
                np.isfinite(weights[valid]).all() and (weights[valid] >= 0).all(), 'site votes')
    for t in range(budget):
        if arm in FIXED:
            address, (sponsor, rank) = plan[t]
            only = sponsor if arm.endswith('single') else None
            ties = 1
        else:
            live = valid if arm == 'sharedStatic' else valid & (first == 0)[:, None]
            candidates = ids[live]
            require(len(candidates) > 0, 'exhausted mapped candidates before budget')
            if arm == 'sharedMax':
                value = np.zeros(candidates.max()+1)
                np.maximum.at(value, candidates, weights[live])
            else:
                value = np.bincount(candidates, weights=weights[live])
            possible = np.unique(candidates)
            tied = possible[value[possible] == value[possible].max()]
            address, ties = int(tied[0]), len(tied)
            sponsor, rank, only = -1, 0, None
        rows, replies = buy(address, only)
        seen[t, rows] = True
        positive = rows[replies]
        new = positive[first[positive] == 0]
        first[new] = t+1
        tickets.append((address, sponsor, rank, ties, pack(rows), pack(positive), pack(new)))
        valid &= ids != address
    require(len({a[0] for a in tickets}) == budget, 'paid duplicate')
    return first, seen, tickets


def optimal(ids, proof, budgets=BUDGETS):
    """Evaluation only. Exact maximum union via subset dominance and bitset DP."""
    masks = {}
    for a, k in np.argwhere(proof):
        key = int(ids[a, k])
        require(key >= 0, 'oracle outside mapping')
        masks[key] = masks.get(key, 0) | (1 << int(a))
    distinct = {}
    for addr in sorted(masks):
        distinct.setdefault(masks[addr], addr)
    choices = {}
    for m in sorted(distinct, key=int.bit_count, reverse=True):
        if not any((m | v) == v for v in choices):
            choices[m] = distinct[m]
    # Equal unions have equal future opportunities. More reads on at most
    # the same actions cannot help, so retain the shortest path to each union.
    paths = {0: ()}
    frontier = [0]
    best = 0
    result = {}
    for n in range(1, max(budgets)+1):
        following = []
        for prior in frontier:
            for m, key in choices.items():
                union = m | prior
                if union in paths:
                    continue
                paths[union] = paths[prior]+(key,)
                following.append(union)
                if union.bit_count() > best.bit_count():
                    best = union
        frontier = following
        if n in budgets:
            result[n] = dict(hits=best.bit_count(), addresses=paths[best])
    return result


def votes(x, i, seed):
    ids = x['ids'][i]
    logits = {k: x['logit_'+k+str(seed)][i] for k in READERS}
    risk = {k: x['risk_'+k+str(seed)][i] for k in FROZEN}
    plans = {k: fixed_plan(ids, risk[k], logits[k], max(BUDGETS)) for k in FROZEN}
    weights = {k: missing.sigmoid(z) for k, z in logits.items()}
    weights.update(coverage=np.ones_like(ids, float), mass=x['mass'][i],
                   sharedStatic=weights['shared'], sharedMax=weights['shared'])
    for name, k in zip(('pH', 'pGeo'), FROZEN, strict=True):
        weights[name] = np.broadcast_to(risk[k][:, None], ids.shape)
        # The C3 site is already trained on unconditional replies. The product
        # with p is a priority heuristic, not a calibrated joint probability.
        weights[name+'_site'] = weights[name]*weights[k]
    require(set(weights) == set(ARMS)-set(FIXED), 'incomplete vote controls')
    return weights, plans


def series(x, proof, seed, writer):
    shape = proof.shape[:-1]
    first = {k: np.zeros(shape, dtype=int) for k in ARMS}
    touch = {k: np.zeros((max(BUDGETS), *shape), bool) for k in ARMS}
    for i, ids in enumerate(x['ids']):
        weights, plans = votes(x, i, seed)
        for arm in ARMS:
            plan = plans['H' if arm.startswith('H') else 'geo'] if arm in FIXED else None
            step, seen, log = replay(ids, tile_response(ids, proof[i]), arm, weights.get(arm), plan)
            first[arm][i] = step
            touch[arm][:, i] = seen
            for t, (addr, *entry) in enumerate(log, 1):
                slot, tile = divmod(addr, native.TILES)
                row, col = divmod(tile, 26)
                require(0 <= slot < x['slots'][i] and native.TILES == 15*26 and
                        addr == slot*390+row*26+col, 'ticket address binding')
                writer.writerow([seed, i, x['group'][i], arm, t, addr, slot, row, col, *entry])
    return first, touch


def old_queue(x, proof, seed, name):
    """Original four actions, with exact deduplicated cost, before any refilling."""
    key = name+str(seed)
    active = x['queue_'+key]
    require(np.array_equal(active, c3.layer.schedule(x['risk_'+key][..., None])[0][..., 0])
            and (active.sum(1) == PRIMARY).all(), 'C3 queue')
    ticket = np.take_along_axis(x['ids'], x['order_'+key][..., :1], 2)[..., 0]
    single, reuse = np.zeros_like(active), np.zeros_like(active)
    paid = []
    for i, ids in enumerate(x['ids']):
        selected = ticket[i, active[i]]
        require((selected >= 0).all(), 'missing first nomination')
        paid.append(len(set(selected)))
        buy = tile_response(ids, proof[i])
        for address in sorted(set(selected)):
            rows, replies = buy(address)
            reuse[i, rows] |= replies
            single[i, rows] |= active[i, rows] & (ticket[i, rows] == address) & replies
    return dict(requests=int(active.sum()), paid=sum(paid), per_history=paid,
                single_hits=int(single.sum()), reuse_hits=int(reuse.sum()))


def metrics(first, touch, budget, bins, group):
    hits = {k: (a > 0) & (a <= budget) for k, a in first.items()}
    results = {}
    for arm, hit in hits.items():
        mapped = touch[arm][:budget]
        seen = mapped.any(0)
        require((~hit | (seen & bins['witnessed'])).all(), 'hit outside mapped support')
        counts = {}
        for k, mask in bins.items():
            counts[k] = dict(total=int(mask.sum()), touched=int((seen & mask).sum()),
                             checks=int((mapped & mask).sum()), hits=int((hit & mask).sum()))
        results[arm] = dict(paid=budget*len(group), hits=int(hit.sum()), checks=int(mapped.sum()),
                            histories=int(hit.any(1).sum()), groups=len(np.unique(group[hit.any(1)])),
                            counts=counts)
        if budget == PRIMARY:
            results[arm]['paired_shared_minus_arm'] = {
                k: c3.grouped_delta(hits['shared'], hit, bins[k], group)
                for k in ('witnessed', 'low_H', 'low_both_outside')}
    return results


def score(out, x, y):
    labels, proof, support = y['labels'], y['proof'], y['witness']
    active = x['mask'].any(-1)
    ids, group = x['ids'], x['group']
    classes = dict(witnessed=support, missing=(labels == 'BLOCK') & ~support,
                   free=active & (labels == 'FREE'), contact=labels == 'CONTACT')
    panel = {k: int(v.sum()) for k, v in classes.items()}
    require(panel == dict(witnessed=105, missing=34, free=617, contact=3)
            and np.array_equal(active, np.tile(native.USE, (23, 1)))
            and np.array_equal(x['mask'], ids >= 0) and proof.dtype == bool
            and np.array_equal(proof.any(2), support) and not (proof & ~x['mask']).any()
            and np.array_equal((labels == 'BLOCK') & support, support)
            and len(np.unique(group)) == 11, 'V11 developer actions and proxy labels')
    panel.update(actions=int(active.sum()), histories=len(group), groups=len(np.unique(group)),
                 addresses=int(x['mask'].sum()), positive_replies=int(proof.sum()))
    action = np.arange(active.shape[1])
    trained = np.stack([training_moves(m) for m in x['moves']])
    strata = dict(original=active & (action == 0), mirrored=active & (action >= 6),
                  other=active & (action >= 2) & (action < 6), train_direction=trained,
                  excluded_direction=active & ~trained, slots3=active & (x['slots'] == 3)[:, None],
                  slots7=active & (x['slots'] == 7)[:, None])
    # The labels, exact supports and oracle are isolated from the purchasing policy.
    upper = [optimal(i, p) for i, p in zip(ids, proof, strict=True)]
    oracle = {n: sum(row[n]['hits'] for row in upper) for n in BUDGETS}
    results = {}
    with (out/'share_reads.csv').open('x', newline='') as f, \
            (out/'share_actions.csv').open('x', newline='') as g:
        reads = csv.writer(f, lineterminator='\n')
        actions = csv.writer(g, lineterminator='\n')
        reads.writerow('seed history group arm step address slot row column sponsor nomination_rank '
                       'ties mapped positive new'.split())
        actions.writerow('seed history group action truth any_support eligible proof_ids original '
                         'mirror_bank train_direction slots p_H p_geo queue_H queue_geo '
                         'first_H first_geo'.split()+list(ARMS))
        for seed in c3.SEEDS:
            p, geo = (x['risk_'+k+str(seed)] for k in FROZEN)
            hq, gq = (x['queue_'+k+str(seed)] for k in FROZEN)
            low = support & (p < .5)
            both = low & (geo < .5)
            bins = dict(**classes, low_H=low, high_H=support & ~low,
                        outside_H=support & ~hq, low_both=both,
                        low_both_outside=both & ~hq & ~gq,
                        **{k: v & support for k, v in strata.items()})
            first, touch = series(x, proof, seed, reads)
            old = {k: old_queue(x, proof, seed, k) for k in FROZEN}
            table = {b: metrics(first, touch, b, bins, group) for b in BUDGETS}
            for b in BUDGETS:
                for name, values in table[b].items():
                    require(values['hits'] <= oracle[b], 'paid hits exceed oracle '+name)
            results[seed] = dict(old_queue=old, budgets=table)
            for i, j in np.argwhere(active):
                site = ids[i, j]
                nominees = [site[x['order_'+name+str(seed)][i, j, 0]] for name in FROZEN]
                actions.writerow([seed, i, group[i], j, labels[i, j], int(support[i, j]),
                                  int(x['mask'][i, j].sum()), pack(sorted(site[proof[i, j]])),
                                  int(j == 0), int(j >= 6), int(trained[i, j]), x['slots'][i],
                                  p[i, j], geo[i, j], int(hq[i, j]), int(gq[i, j]), *nominees,
                                  *(first[k][i, j] for k in ARMS)])
    return dict(panel=panel, primary=PRIMARY, arms=ARMS, oracle_hits=oracle, oracle_by_history=upper,
                results=results, scope='Old V11 HSSD/ProcTHOR. Original #0 and alternative straight '
                'displacements, mirror pairs #6..19 vs #20..33, no curved paths. BLOCK is an '
                'action-table label. Hits refer to old proxy counts, no veto, clearance, timing '
                'benefit or executed action. Low bins and direction/slot strata count witnessed only. '
                'Arm columns in share_actions are first hit steps with zero for none. '
                'Ticket slot s maps to frame 4*(s+1). IDs are local to one history.')


def run(out, root, parent, device):
    require(device in ('cpu', 'cuda') and torch.cuda.device_count() == int(device == 'cuda'),
            'explicit worker')
    train.settings(device)
    tr, dev = multi.inputs(root, root/'outputs'/missing.CACHE, missing.PIN)
    for grid in (tr, dev):
        refine.verify_grid(grid)
    x = refine.locked(parent, dev)
    x['mass'] = dev['geo'][..., 16:].sum(-1)
    ref = native.targets(root, tr, 'train')
    active = tr['mask'].any(2)
    require(not set(tr['group']) & set(dev['group']) and (active.sum(1) == 22).all()
            and (tr['y'] == 1).sum() == 80 and native.LAYERS == (15, 33)
            and np.array_equal(tr['y'][active], ref['labels'][active] == 'BLOCK')
            and ref['witness'][active].sum() == 61 and np.array_equal(tr['proof'], ref['proof']),
            'training supervision and partition')
    config = dict(seeds=c3.SEEDS, fits=net.FITS, arms=ARMS, device=device, epochs=train.EPOCHS,
                  batch=c3.BATCH, budgets=BUDGETS, primary=PRIMARY, shortlist=multi.BUDGET,
                  precision='float64', source='HY contextual B15/B33 hidden BF16, 2x2 FP64 means',
                  optimizer='AdamW', learning_rate=.002, weight_decay=.01, clip=2.,
                  actions=int(active.sum()), risk=80, support=61, address_set=.12,
                  cross_action=net.COEFFICIENT, value='first-read positive counts normalized per history',
                  update='retire paid addresses and covered actions, preserve all other priors',
                  loss_columns=['total', 'address', 'shared', 'gradient_norm'])
    print('config', config, flush=True)
    cfg = dump(out/'config.json', config)
    traces = net.predict(out, parent, tr, dev, x, device)
    del tr, dev
    path = out/'predictions.npz'
    receipt = dict(cache=missing.PIN, parent=refine.PIN, inputs=multi.INPUTS, seeds=c3.SEEDS,
                   config=cfg, device=device, gpu=train.memory(device), script=digest(__file__),
                   network=digest(net.__file__), training=dump(out/'training.json', traces),
                   predictions=multi.save(path, x))
    seal = dump(out/'seal.json', receipt)
    print('sealed', seal, flush=True)
    x = multi.read(path, receipt['predictions'])
    y = native.targets(root, x, 'dev')
    summary = dump(out/'summary.json', score(out, x, y))
    files = {name: digest(out/name) for name in ('share_actions.csv', 'share_reads.csv', 'summary.json')}
    done = dict(receipt, seal=seal, private=multi.save(out/'private.npz', y), summary=summary,
                files=files, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('done.json', dump(out/'done.json', done), flush=True)


if __name__ == '__main__':
    dst, project, folder, worker = sys.argv[1:]
    run(Path(dst), Path(project), Path(folder), worker)
