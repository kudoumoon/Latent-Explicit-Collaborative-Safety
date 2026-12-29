"""E4.68-C. V11 development only, no action execution or C5 weight transfer.

    python -B -m experiments.E4_68C_future.transfer OUT ROOT cuda [6801]

An auxiliary predicts a later *old* slot's measured support, using selected
addresses up through the preceding slot. HY already contextualized these
vectors over the observed history. This is a masked readout test, not a causal
forecast of scenes after executing the action.
"""
import csv
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C22_segment import layer
from experiments.E4_67C24_reader import multi, native, train
from experiments.E4_67C24_reader.model import address_loss
from experiments.E4_68B_value import missing
from wms.safemove import require


SEEDS = (2401, 6801, 6802)
FITS = ('H', 'plain', 'shuffled', 'geo', 'RGB', 'scene')
SWAPS = ('time', 'space')
SLOTS = native.MAX_CELLS // native.TILES
BATCH = 4
AUX = .65


def compact_ids(x, i):
    """Recover the immutable compact bank's local slot/tile addresses."""
    mask = x['mask'][i]
    index = x['index'][i][mask]
    raw = x['ids'][i][mask]
    ids = np.unique(raw)
    require(np.array_equal(index, 1+np.searchsorted(ids, raw))
            and ids.min() >= 0 and ids.max() < x['slots'][i]*native.TILES,
            'compact source mapping')
    return ids


def permutations(ids):
    """Both interventions permute exactly the same history-level sources.

    Take the bipartite 2-core of times and tile coordinates, then rotate within
    each fixed tile or each fixed time. Outside the core the input is unchanged.
    The alternative source need not be nominated by the same movement.
    """
    require(ids.ndim == 1 and len(ids) and ids.min() >= 0
            and (np.diff(ids) > 0).all(), 'source order')
    axes = np.divmod(ids, native.TILES)
    core = np.ones(len(ids), dtype=bool)
    while True:
        keep = core.copy()
        for axis in axes:
            keep &= np.bincount(axis[core], minlength=axis.max()+1)[axis] >= 2
        if np.array_equal(keep, core):
            break
        core = keep
    result = {}
    for name, fixed in zip(SWAPS, reversed(axes), strict=True):
        donor = np.arange(len(ids))
        for value in np.unique(fixed[core]):
            selected = np.flatnonzero(core & (fixed == value))
            donor[selected] = np.roll(selected, len(selected)//2)
        require(np.array_equal(fixed[donor], fixed)
                and np.array_equal(donor != np.arange(len(ids)), core)
                and np.array_equal(np.sort(donor), np.arange(len(ids))), 'unmatched swaps')
        result[name] = np.r_[0, donor+1]
    return result


def views(root, x, split):
    """Read only observation fields. No development outcomes in this function."""
    base = root/'outputs'
    fi, gi, keys = native._panel(base, split)
    require(np.array_equal(keys, x['keys']), 'observation keys')
    rgb = np.zeros((*x['h'].shape[:2], 2, 3))
    scene = np.zeros((len(keys), 2, *x['h'].shape[-2:]))
    shifts = {k: np.empty_like(x['index']) for k in SWAPS} if split == 'dev' else {}
    changed = {k: np.empty_like(x['mask']) for k in shifts}
    for i, key in enumerate(keys):
        ids = compact_ids(x, i)
        mask = x['mask'][i]
        require(np.allclose(x['geo'][i, ..., 15][mask]*11,
                            1+x['ids'][i][mask]//native.TILES), 'slot registration')
        color, moves = native._fields(base/native.GEOMETRY/(key+'.npz'),
                                      gi[key]['sha'], ('R', 'moves'))
        require(color.shape == (fi[key]['slots']*native.TILES, 3)
                and np.isfinite(color).all() and np.array_equal(moves, x['moves'][i]),
                'registered RGB')
        c = color[ids]/255.
        rgb[i, 1:len(ids)+1] = np.stack([c, c*c], axis=1)
        # Single mean of the fixed, deduplicated C24 bank for this history.
        bank = x['h'][i, :len(ids)+1]
        scene[i, 1] = bank[1:].mean(0)
        if shifts:
            for k, idx in permutations(ids).items():
                shifts[k][i] = idx[x['index'][i]]
                altered = (bank[idx] != bank).any((1, 2))
                changed[k][i] = altered[x['index'][i]]
    result = dict(H=x, RGB=dict(x, h=rgb),
                  scene=dict(x, h=scene, index=x['mask'].astype(np.int64)))
    result.update({k: dict(x, index=v) for k, v in shifts.items()})
    return result, changed


def support_slots(root, x, split, reference):
    """Use the full C2 count table, including cells omitted by the 96-address cap."""
    base = root/'outputs'
    _, gi, keys = native._panel(base, split)
    require(np.array_equal(keys, x['keys']), 'support keys')
    table = np.zeros((*x['mask'].shape[:2], SLOTS), bool)
    for i, key in enumerate(keys):
        counts, = native._fields(base/native.GEOMETRY/(key+'.eval.npz'),
                                 gi[key]['evaluation'], ('count',))
        table[i, :, :x['slots'][i]] = counts.reshape(34, x['slots'][i], native.TILES).any(2)
    require(np.array_equal(table.any(-1), reference['witness']), 'all-slot support binding')
    return table


def eligibility(x):
    """Require at least one prefix address and an existing successor slot."""
    end = np.arange(SLOTS-1)
    first = np.where(x['mask'], x['ids']//native.TILES, SLOTS).min(2)
    return (first[..., None] <= end) & (end+1 < x['slots'][:, None, None])


def auxiliary_labels(table, valid):
    """Shift among actions within each history and prediction time only."""
    target = np.where(valid, table[..., 1:], -1)
    shuffled = target.copy()
    for i, t in np.argwhere(valid.any(1)):
        a = np.flatnonzero(valid[i, :, t])
        shuffled[i, a, t] = np.roll(target[i, a, t], len(a)//2)
    require(np.array_equal(np.sort(target, axis=1), np.sort(shuffled, axis=1))
            and np.array_equal(shuffled >= 0, valid), 'shuffle changed marginal or mask')
    return target, shuffled


class TemporalReader(nn.Module):
    """Attend to sites within each old slot, then to slots within each prefix."""
    def __init__(self, channels, geometry, geo_only=False, width=24):
        super().__init__()
        self.geo_only = geo_only
        self.site = nn.Linear(geometry+4, width)
        self.move = nn.Linear(5, width)
        self.norm = nn.LayerNorm(width)
        self.send = nn.Linear(width, 4)
        self.read = nn.Linear(width, 1)
        self.merge = nn.Sequential(nn.Linear(3*width, width), nn.SiLU(), nn.Linear(width, width))
        self.address = nn.Linear(width, 1)
        self.risk = nn.Sequential(nn.Linear(6*width, width), nn.SiLU(), nn.Linear(width, 1))
        self.later = nn.Sequential(nn.Linear(5*width+1, width), nn.SiLU(), nn.Linear(width, 1))
        self.visual = nn.Sequential(nn.Linear(3*width, width), nn.SiLU())
        self.layers = nn.ModuleList(nn.Linear(channels, width) for _ in range(2))
        self.register_buffer('centre', torch.zeros(2, channels))
        self.register_buffer('scale', torch.ones(2, 1))

    def forward(self, h, index, geo, segment, moves, mask, slot):
        x = (h-self.centre)/self.scale
        if self.geo_only:
            x = torch.zeros_like(x)
        a, b = (layer(x[:, :, j]) for j, layer in enumerate(self.layers))
        visual = self.visual(torch.cat((a, b, b-a), -1))
        v = visual[torch.arange(len(h), device=h.device)[:, None, None], index]
        length = moves.norm(dim=-1, keepdim=True)
        action = self.move(torch.cat([moves, length, moves/length.clamp_min(1.e-10)], -1))
        state = self.norm(self.site(torch.cat((geo, segment), -1)) + v + action.unsqueeze(-2))

        # [batch, action, slot, segment, site]. Empty slots contribute no value.
        clock = torch.arange(SLOTS, device=h.device)
        valid = (clock[:, None] == slot.unsqueeze(-2)) & mask.unsqueeze(-2)
        local = (self.send(state)+torch.log(.01+segment)).transpose(-1, -2).unsqueeze(-3)
        weights = local.masked_fill(~valid.unsqueeze(-2), -1e6).softmax(-1)*valid.unsqueeze(-2)
        per_slot = (weights.flatten(-3, -2) @ state).unflatten(-2, (SLOTS, 4))
        # [batch, action, segment, prefix, observed slot]. A prefix cannot
        # attend to later readout positions or missing slots.
        available = valid.any(-1).unsqueeze(-2) & (clock <= clock[:, None])
        logits = self.read(per_slot).squeeze(-1).transpose(-1, -2).unsqueeze(-2)
        attention = logits.masked_fill(~available.unsqueeze(-3), -1e6).softmax(-1)
        context = (attention*available.unsqueeze(-3)) @ per_slot.transpose(-3, -2)
        prefix = context.transpose(-3, -2)
        final = prefix[..., -1, :, :]
        linked = (.01+segment) @ final / 1.04
        state = state+self.merge(torch.cat((state, linked, state*linked), -1))
        mean = (state*mask[..., None]).sum(-2)/mask.sum(-1, keepdim=True).clamp_min(1)
        risk = self.risk(torch.cat((action, mean, final.flatten(-2)), -1)).squeeze(-1)
        past = prefix[..., :-1, :, :].flatten(-2)
        when = ((clock[1:]+1).to(h.dtype)/SLOTS).view(1, 1, -1, 1)
        future = self.later(torch.cat((past, action.unsqueeze(-2).expand_as(prefix[..., :-1, 0, :]),
                                       when.expand(*past.shape[:-1], 1)), -1)).squeeze(-1)
        return risk, self.address(state).squeeze(-1), future


def objective(outputs, inputs, label, proof, target, use_aux):
    risk, site, later = outputs
    active = label >= 0
    bce = (F.softplus(risk)-risk*label)[active].mean()
    lengths = inputs['moves'].norm(dim=-1)
    same = torch.isclose(lengths.unsqueeze(2), lengths.unsqueeze(1), atol=1.e-9, rtol=1.e-9)
    pairs = same & (label[..., None] == 1) & (label.unsqueeze(-2) == 0)
    ranking = (F.softplus(risk.unsqueeze(-2)-risk[..., None])*pairs).sum()/pairs.sum().clamp_min(1)
    address = address_loss(site, proof, inputs['mask'])
    eligible = target >= 0
    auxiliary = ((F.softplus(later)-later*target)*eligible).sum()/eligible.sum().clamp_min(1)
    loss = bce+.15*ranking+.65*address
    if use_aux:
        loss = loss+AUX*auxiliary
    return loss, torch.stack((bce, ranking, address, auxiliary)).detach()


def batch(x, rows, device):
    data = train.batch(x, rows, device)
    data['slot'] = torch.as_tensor(x['ids'][rows]//native.TILES, device=device)
    return data


def load(path, pin, device):
    require(digest(path) == pin, 'reader checkpoint')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = TemporalReader(**checkpoint['config']).double()
    model.load_state_dict(checkpoint['model'])
    return model.eval().to(device)


def fit(path, x, target, mode, seed, device):
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = np.arange(len(x['keys']))
    cfg = dict(channels=x['h'].shape[-1], geometry=x['geo'].shape[-1], geo_only=mode == 'geo')
    model = TemporalReader(**cfg).double().to(device)
    mu, scale = train.statistics(x, rows)
    model.centre.copy_(torch.from_numpy(mu))
    model.scale.copy_(torch.from_numpy(scale))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    data = batch(x, rows, device)
    y = torch.as_tensor(x['y'], device=device, dtype=torch.float64)
    proof = torch.as_tensor(x['proof'], device=device)
    later = torch.as_tensor(target, device=device, dtype=torch.float64)
    trace = []
    for epoch in range(train.EPOCHS):
        order = rng.permutation(rows)
        losses = []
        for j in range(0, len(rows), BATCH):
            take = torch.as_tensor(order[j:j+BATCH], device=device)
            inputs = {k: v.index_select(0, take) for k, v in data.items()}
            opt.zero_grad(set_to_none=True)
            loss, parts = objective(model(**inputs), inputs, y[take], proof[take],
                                    later[take], mode != 'plain')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(torch.cat((loss.detach()[None], parts, norm[None])))
        row = torch.stack(losses).mean(0).cpu().tolist()
        require(np.isfinite(row).all(), 'nonfinite loss')
        trace.append(row)
        if epoch in (0, 5, 11, 17, train.EPOCHS-1):
            print(path.name, 'epoch', epoch+1, row, time.monotonic()-start, flush=True)
    with path.open('xb') as stream:
        torch.save(dict(config=cfg, model=model.state_dict(), mode=mode, seed=seed,
                        epochs=train.EPOCHS), stream)
    pin = digest(path)
    deployed = load(path, pin, device)
    for key, value in model.state_dict().items():
        require(torch.equal(value, deployed.state_dict()[key]) and torch.isfinite(value).all(),
                'checkpoint mismatch')
    return deployed, dict(weights=pin, losses=trace, parameters=sum(p.numel() for p in model.parameters()),
                          seconds=time.monotonic()-start)


@torch.no_grad()
def infer(model, x, device):
    outputs = []
    rows = np.arange(len(x['keys']))
    for j in range(0, len(rows), BATCH):
        inputs = batch(x, rows[j:j+BATCH], device)
        result = model(**inputs)
        reversed_inputs = {k: v if k == 'h' else v.flip(1) for k, v in inputs.items()}
        for a, b in zip(result, model(**reversed_inputs), strict=True):
            torch.testing.assert_close(a, b.flip(1), rtol=1.e-10, atol=1.e-11)
        outputs.append(tuple(v.cpu().numpy() for v in result))
    risk, site, later = (np.concatenate(a) for a in zip(*outputs, strict=True))
    require(all(np.isfinite(v).all() for v in (risk, site, later)), 'reader predictions')
    mask = x['mask']
    order = np.argsort(np.where(mask, -site, np.inf), axis=2, kind='stable')[..., :4]
    order = np.where(np.arange(4) < mask.sum(-1, keepdims=True), order, -1)
    multi.check_order(order, mask)
    return (np.where(mask.any(-1), missing.sigmoid(risk), np.nan), order,
            np.where(eligibility(x), missing.sigmoid(later), np.nan))


def fit_all(out, tr, dev, target, shuffled, seeds, device):
    x = dev['H']
    result = {k: x[k] for k in (*multi.FIELDS, 'moves', 'mask')}
    traces = {}
    for seed in seeds:
        for mode in FITS:
            key = mode+str(seed)
            view = mode if mode in ('scene', 'RGB') else 'H'
            model, traces[key] = fit(out/(key+'.pt'), tr[view],
                                     shuffled if mode == 'shuffled' else target, mode, seed, device)
            for name in (('H', *SWAPS) if mode == 'H' else (mode,)):
                arm = name+str(seed)
                src = name if name in SWAPS else view
                r, order, later = infer(model, dev[src], device)
                result['risk_'+arm] = r
                result['order_'+arm] = order
                result['later_'+arm] = later
    return result, traces


def grouped_delta(new, old, mask, group):
    """Count paired changes, giving each group with an eligible case one vote."""
    rows = {}
    for g in np.unique(group[mask.any(1)]):
        include = mask & (group == g)[:, None]
        rows[str(g)] = [int(include.sum()), int((include & new & ~old).sum()),
                        int((include & old & ~new).sum())]
    rates = {g: (a-b)/n for g, (n, a, b) in rows.items()}
    leave = {g: (sum(rates.values())-v)/(len(rows)-1) for g, v in rates.items()} if len(rows) > 1 else {}
    return dict(group_n_gain_loss=rows, macro_delta=float(np.mean(list(rates.values()))) if rows else None,
                leave_one_macro=leave, gain=sum(r[1] for r in rows.values()),
                loss=sum(r[2] for r in rows.values()))


def paired(results, bins, group, seeds):
    compared = {}
    for seed in seeds:
        primary = 'H'+str(seed)
        for mode in (*FITS[1:], *SWAPS):
            other = mode+str(seed)
            changes = {}
            for metric in ('alert', 'top4', 'first', 'four'):
                for scope, mask in bins.items():
                    if metric in ('first', 'four') and scope != 'witnessed':
                        continue
                    changes[metric+'_'+scope] = grouped_delta(
                        results[primary][metric], results[other][metric], mask, group)
            compared[primary+'_vs_'+other] = changes
    return compared


def score(out, x, y, table, seeds):
    labels, proof, group = y['labels'], y['witness'], x['group']
    block = labels == 'BLOCK'
    active = x['mask'].any(2)
    bins = dict(missing=block & ~proof, witnessed=proof, free=(labels == 'FREE') & active,
                contact=labels == 'CONTACT')
    panel = {k: int(v.sum()) for k, v in bins.items()}
    h, a, b = layer.mirrors(labels)
    unproved = bins['missing']
    outside = group.astype(str) != '105'
    require(panel == dict(missing=34, witnessed=105, free=617, contact=3)
            and len(h) == 55 and unproved[h, a].sum() == 20
            and np.array_equal(proof, y['proof'].any(2))
            and len(np.unique(group)) == 11 and unproved[outside].sum() == 18,
            'development reference binding')
    valid = eligibility(x)
    target = table[..., 1:]
    panel.update(groups=11, histories=len(group), movements=int(active.sum()),
                 missing_groups=int(len(np.unique(group[unproved.any(1)]))),
                 missing_outside_105=int(unproved[outside].sum()), mirrors=len(h),
                 missing_mirrors=int(unproved[h, a].sum()), top4_ceiling=layer.ceiling(unproved),
                 selected_sites=int(x['mask'].sum()), legal_sites=int(x['width'].sum()),
                 next_available=int(((x['slots']-1)*active.sum(1)).sum()),
                 next_eligible=int(valid.sum()), next_positive=int(target[valid].sum()),
                 next_per_slot=valid.sum((0, 1)).tolist(), multi_slot_actions=int(
                     ((np.ptp(np.where(x['mask'], x['ids']//native.TILES,
                                       x['ids'][..., :1]//native.TILES), axis=2) > 0) & active).sum()))
    panel['swap_source_addresses'] = int(x['swapped'].sum())
    panel['swap_actions'] = int(x['swapped'].any(-1).sum())
    panel['swap_missing_actions'] = int(x['swapped'][unproved].any(-1).sum())
    for name in SWAPS:
        panel[name+'_different_vectors'] = int(x['changed_'+name].sum())
    results, single = {}, {}
    for seed in seeds:
        for mode in (*FITS, *SWAPS):
            arm = mode+str(seed)
            p, order, later = (x[k+'_'+arm] for k in ('risk', 'order', 'later'))
            multi.check_order(order, x['mask'])
            hit = (order >= 0) & np.take_along_axis(y['proof'], np.maximum(order, 0), 2)
            queue, ties = layer.schedule(p[..., None])
            q, alarm = queue[..., 0], p >= .5
            results[arm] = dict(alert=alarm, top4=q, first=hit[..., 0], four=hit.any(-1))
            require((q.sum(1) == 4).all() and not q[:, 1].any()
                    and np.array_equal(np.isfinite(later), valid), 'queue or next-slot mask')
            strict = p[h, a] > p[h, b]
            joint = alarm[h, a] & ~alarm[h, b]
            err = (p-block)**2
            row = dict(alert={k: int(alarm[m].sum()) for k, m in bins.items()},
                       top4={k: int(q[m].sum()) for k, m in bins.items()}, top4_ties=int(ties.sum()),
                       risk_brier=float(err[active].mean()),
                       macro_risk_brier=float(np.mean([err[group == g][:, native.USE].mean()
                                                      for g in np.unique(group)])),
                       missing_brier=float(err[unproved].mean()),
                       missing_alert_outside_105=int(alarm[outside][unproved[outside]].sum()),
                       missing_top4_outside_105=int(q[outside][unproved[outside]].sum()),
                       mirror=int(strict.sum()), mirror_joint=int(joint.sum()),
                       mirror_ties=int((p[h, a] == p[h, b]).sum()),
                       missing_mirror=int(strict[unproved[h, a]].sum()),
                       missing_joint=int(joint[unproved[h, a]].sum()),
                       first_hit=int(hit[..., 0].sum()), four_hit=int(hit.any(-1).sum()),
                       queued_hit=int((hit[..., 0] & q).sum()),
                       next_brier=(float(np.square(later[valid]-target[valid]).mean())
                                   if mode != 'plain' else None))
            if mode in SWAPS:
                delta = p-x['risk_H'+str(seed)]
                row.update(mean_probability_change=float(np.abs(delta[active]).mean()),
                           alert_flips=int((alarm != (x['risk_H'+str(seed)] >= .5)).sum()))
            single[arm] = row
    path = out/'warnings.csv'
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('arm history group action truth any_support p alert selected first_proof '
                        'four_proof first_id sites swapped_vectors nonidentical_vectors'.split())
        for arm, r in results.items():
            p, order = x['risk_'+arm], x['order_'+arm]
            name = arm[:-4]
            swapped = x['swapped'].sum(-1) if name in SWAPS else np.zeros_like(p, int)
            changed = x['changed_'+name].sum(-1) if name in SWAPS else np.zeros_like(p, int)
            for i, j in np.argwhere(active):
                writer.writerow([arm, i, group[i], j, labels[i, j], int(proof[i, j]), p[i, j],
                                 int(r['alert'][i, j]), int(r['top4'][i, j]), int(r['first'][i, j]),
                                 int(r['four'][i, j]), x['ids'][i, j, order[i, j, 0]],
                                 x['mask'][i, j].sum(), swapped[i, j], changed[i, j]])
    return dict(scope='V11 old development, masked old slots, no future rollout or veto',
                panel=panel, single=single, paired=paired(results, bins, group, seeds))


def run(out, root, device, seeds):
    require(device in ('cpu', 'cuda') and torch.cuda.device_count() == int(device == 'cuda'),
            'explicit worker device')
    require(seeds == SEEDS or (len(seeds) == 1 and seeds[0] in SEEDS), 'registered seed')
    train.settings(device)
    train_x, dev_x = multi.inputs(root, root/'outputs'/missing.CACHE, missing.PIN)
    ref = native.targets(root, train_x, 'train')
    use = train_x['mask'].any(2)
    require(np.array_equal(train_x['y'][use], ref['labels'][use] == 'BLOCK')
            and np.array_equal(train_x['proof'], ref['proof'])
            and (use.sum(1) == 22).all() and int((train_x['y'] == 1).sum()) == 80
            and ref['witness'][use].sum() == 61
            and np.array_equal(dev_x['mask'].any(2), np.tile(native.USE, (23, 1))),
            'C7-F eligibility and supervision')
    tr, _ = views(root, train_x, 'train')
    dev, changed = views(root, dev_x, 'dev')
    table = support_slots(root, train_x, 'train', ref)
    valid = eligibility(train_x)
    target, shuffled = auxiliary_labels(table, valid)
    require(valid.any() and (target == 1).any(), 'no eligible next-slot positives')
    config = dict(seeds=seeds, arms=FITS, swaps=SWAPS, batch=BATCH, epochs=train.EPOCHS,
                  auxiliary=AUX, optimizer='AdamW', learning_rate=.002, weight_decay=.01,
                  clip=2., precision='float64', budget=multi.BUDGET, device=device,
                  loss_columns=['total', 'risk', 'rank', 'address', 'next', 'gradient_norm'],
                  rows=int(use.sum()), risk=80, support=61,
                  next_available=int(((train_x['slots']-1)*use.sum(1)).sum()),
                  next_eligible=int(valid.sum()), next_positive=int((target == 1).sum()),
                  next_eligible_by_slot=valid.sum((0, 1)).tolist(),
                  changed_targets=int((target != shuffled).sum()))
    print('config', config, flush=True)
    cfg = dump(out/'config.json', config)
    x, traces = fit_all(out, tr, dev, target, shuffled, seeds, device)
    x['swapped'] = dev['time']['index'] != dev_x['index']
    require(np.array_equal(x['swapped'], dev['space']['index'] != dev_x['index']),
            'unmatched temporal and spatial perturbations')
    for name in SWAPS:
        x['changed_'+name] = changed[name]
        x['donors_'+name] = dev[name]['index']
    del train_x, dev_x, tr, dev
    path = out/'predictions.npz'
    receipt = dict(cache=missing.PIN, inputs=multi.INPUTS, control=native.C4,
                   seeds=seeds, device=device, gpu=train.memory(device), config=cfg,
                   script=digest(__file__), training=dump(out/'training.json', traces),
                   predictions=multi.save(path, x))
    seal = dump(out/'seal.json', receipt)
    print('sealed', seal, flush=True)
    x = multi.read(path, receipt['predictions'])
    y = native.targets(root, x, 'dev')
    y['support_slots'] = support_slots(root, x, 'dev', y)
    summary = score(out, x, y, y['support_slots'], seeds)
    done = dict(receipt, seal=seal, private=multi.save(out/'private.npz', y),
                summary=dump(out/'summary.json', summary), files={'warnings.csv': digest(out/'warnings.csv')},
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('done.json', dump(out/'done.json', done), flush=True)


if __name__ == '__main__':
    dst, project, worker, *args = sys.argv[1:]
    run(Path(dst), Path(project), worker, tuple(map(int, args)) if args else SEEDS)
