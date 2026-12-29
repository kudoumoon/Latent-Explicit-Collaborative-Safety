"""E4.68-D V11. One precommitted requery after a local proxy miss.

    python -B -m experiments.E4_68D_update.requery OUT ROOT C68TRANS1_RUN cuda

Use the frozen C3 first source and independent risk queue. A zero at a selected
address only ends that particular lookup. It proves neither free space nor
absence of physical hazards. No action, physical verifier or memory update.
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
from experiments.E4_67C24_reader import multi, native, train
from experiments.E4_67C24_reader.model import address_loss
from experiments.E4_68B_value import missing
from experiments.E4_68C_future import refine, transfer as c3
from wms.safemove import require


FITS = ('pair', 'blind', 'pairGeo')
ANCHORS = ('H', 'geo')
ARMS = (*FITS, 'pairSpace', 'static', *ANCHORS, 'same', 'other', 'complement')


def training_anchors(ids):
    """By nominal mass, first four and best different slot if additional."""
    valid = ids >= 0
    slots = ids // native.TILES
    other = valid & (slots != slots[..., :1])
    best = other.argmax(-1)
    top = np.arange(4)
    first = np.where(valid[..., :4], top, -1)
    extra = np.where(other.any(-1) & (best >= 4), best, -1)
    return np.concatenate((first, extra[..., None]), -1)


def remaining(mask, anchors):
    """Axes [history, action, anchor, candidate]. No unused address is negative evidence."""
    sites = torch.arange(mask.shape[-1], device=mask.device)
    used = (anchors[..., None] == sites) & mask.unsqueeze(-2)
    return used, mask.unsqueeze(-2) & ~used & used.any(-1, keepdim=True)


def objective(scores, proof, mask, anchors):
    first, second = scores
    used, left = remaining(mask, anchors)
    actual_miss = ~(proof.unsqueeze(-2) & used).any(-1, keepdim=True)
    full = address_loss(first, proof, mask)
    conditional = address_loss(second, proof.unsqueeze(-2), left & actual_miss)
    return .5*(full+conditional), torch.stack((full, conditional)).detach()


def relation(geo, segment, slot, selected):
    """Distances between nominal sweep samples only. No measured depths.

    Approximate each tile by its mean ray at the query-weighted axial depth.
    Different cameras use a shared world frame. Segment TV gives the fraction
    of normalized nominal mass that does not overlap the first site's profile.
    """
    query = geo[..., 16:]
    depth = (torch.arange(80, dtype=geo.dtype, device=geo.device)+.5)*.05
    mean = (query*depth).sum(-1, keepdim=True)/query.sum(-1, keepdim=True).clamp_min(.25)
    camera = geo[..., 6:15:4]
    ray = geo[..., :3]
    centre = camera+ray*mean

    def difference(value):
        return value.unsqueeze(-3)-(selected @ value).unsqueeze(-2)

    dt = difference(slot[..., None].to(geo.dtype))
    change = difference(segment)
    offset = difference(centre)
    return torch.cat((dt/c3.SLOTS, (dt == 0).to(geo.dtype),
                      difference(camera).norm(dim=-1, keepdim=True),
                      difference(ray).norm(dim=-1, keepdim=True), offset,
                      offset.norm(dim=-1, keepdim=True), change,
                      .5*change.abs().sum(-1, keepdim=True)), -1)


class Requery(nn.Module):
    """Predict support at each remaining site under a single observed miss."""
    def __init__(self, mode, channels=2048, width=24):
        super().__init__()
        require(mode in FITS, 'requery mode')
        self.mode = mode
        self.register_buffer('centre', torch.zeros(2, channels))
        self.register_buffer('scale', torch.ones(2, 1))
        self.layers = nn.ModuleList(nn.Linear(channels, width) for _ in range(2))
        self.visual = nn.Sequential(nn.Linear(3*width, width), nn.SiLU())
        self.site = nn.Linear(96+4, width)
        self.move = nn.Linear(5, width)
        self.norm = nn.LayerNorm(width)
        self.first = nn.Linear(width, 1)
        self.revise = nn.Sequential(nn.Linear(3*width+13, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, h, index, geo, segment, moves, mask, slot, anchors):
        x = (h-self.centre)/self.scale
        if self.mode == 'pairGeo':
            x = torch.zeros_like(x)
        a, b = (proj(x[:, :, i]) for i, proj in enumerate(self.layers))
        visual = self.visual(torch.cat((a, b, b-a), -1))
        local = visual[torch.arange(len(h), device=h.device)[:, None, None], index]
        action = self.move(torch.cat((moves, moves.norm(dim=-1, keepdim=True),
                                      F.normalize(moves, dim=-1)), -1))
        state = self.norm(local+self.site(torch.cat((geo, segment), -1))+action.unsqueeze(-2))
        score = self.first(state).squeeze(-1)
        selected = remaining(mask, anchors)[0].to(h.dtype)
        anchor = (selected @ state).unsqueeze(-2)
        pair = relation(geo, segment, slot, selected)
        if self.mode == 'blind':
            anchor, pair = torch.zeros_like(anchor), torch.zeros_like(pair)
        candidate = state.unsqueeze(-3).expand(*pair.shape[:-1], state.shape[-1])
        features = torch.cat((candidate, anchor.expand_as(candidate), anchor*candidate, pair), -1)
        return score, score.unsqueeze(-2)+self.revise(features).squeeze(-1)


def fit(out, tr, anchors, mode, seed, device):
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = np.arange(len(tr['keys']))
    model = Requery(mode).double().to(device)
    mu, scale = train.statistics(tr, rows)
    model.centre.copy_(torch.from_numpy(mu))
    model.scale.copy_(torch.from_numpy(scale))
    data = c3.batch(tr, rows, device)
    data['anchors'] = torch.as_tensor(anchors, device=device)
    proof = torch.as_tensor(tr['proof'], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    trace = []
    for epoch in range(train.EPOCHS):
        order = rng.permutation(rows)
        losses = []
        for j in range(0, len(order), c3.BATCH):
            take = torch.as_tensor(order[j:j+c3.BATCH], device=device)
            part = {k: v.index_select(0, take) for k, v in data.items()}
            opt.zero_grad(set_to_none=True)
            loss, terms = objective(model(**part), proof[take], part['mask'], part['anchors'])
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(torch.cat((loss.detach()[None], terms, norm[None])))
        row = torch.stack(losses).mean(0).cpu().tolist()
        require(np.isfinite(row).all(), 'nonfinite requery loss')
        trace.append(row)
        if epoch in (0, 5, 11, 17, train.EPOCHS-1):
            print(mode, seed, epoch+1, row, time.monotonic()-start, flush=True)
    path = out/(mode+str(seed)+'.pt')
    with path.open('xb') as stream:
        torch.save(dict(mode=mode, model=model.state_dict(), seed=seed, epochs=train.EPOCHS), stream)
    pin = digest(path)
    data = torch.load(path, map_location='cpu', weights_only=True)
    deployed = Requery(data['mode']).double()
    deployed.load_state_dict(data['model'])
    deployed.to(device).eval()
    for k, value in model.state_dict().items():
        require(torch.equal(deployed.state_dict()[k], value) and torch.isfinite(value).all(),
                'requery checkpoint mismatch')
    return deployed, dict(weights=pin, losses=trace, seconds=time.monotonic()-start,
                          parameters=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def infer(model, dev, anchors, device):
    rows = np.arange(len(dev['keys']))
    batch = []
    for j in range(0, len(rows), c3.BATCH):
        take = rows[j:j+c3.BATCH]
        part = c3.batch(dev, take, device)
        part['anchors'] = torch.as_tensor(anchors[take], device=device)
        output = model(**part)
        reverse = {k: v if k == 'h' else v.flip(1) for k, v in part.items()}
        for a, b in zip(output, model(**reverse), strict=True):
            torch.testing.assert_close(a, b.flip(1), rtol=1.e-10, atol=1.e-11)
        batch.append(tuple(v.cpu().numpy() for v in output))
    first, second = (np.concatenate(seq) for seq in zip(*batch, strict=True))
    require(np.isfinite(first).all() and np.isfinite(second).all(), 'requery scores')
    return first, second


def at(array, index):
    """Index -1 denotes no lookup and must be masked by the caller."""
    return np.take_along_axis(array, np.maximum(index, 0)[..., None], -1)[..., 0]


def alternatives(ids, first):
    mask = ids >= 0
    require(np.array_equal(first >= 0, mask.any(-1)) and
            at(mask, first)[first >= 0].all(), 'first address')
    left = mask & (np.arange(ids.shape[-1]) != first[..., None])
    same = (ids // native.TILES == (at(ids, first) // native.TILES)[..., None]) & left
    return left, same, left & ~same


def pick(scores, left):
    index = np.where(left, scores, -np.inf).argmax(-1)
    return np.where(left.any(-1), index, -1)


def rules(dev, first, orders):
    """Prefer a given slot class, break ties by the C24 nominal order.

    Both classes are eligible, even when the preferred class is absent.
    For C3 a single exclusion can only promote the original runner-up.
    """
    left, same, other = alternatives(dev['ids'], first)
    segment = dev['segment']
    anchor = np.take_along_axis(segment, np.maximum(first, 0)[..., None, None], axis=2)
    novelty = .5*np.abs(segment-anchor).sum(-1)
    mass = dev['geo'][..., 16:].sum(-1)
    result = dict(same=pick(same, left), other=pick(other, left),
                  complement=pick(mass*novelty, left))
    for name, order in orders.items():
        result[name] = np.where(order[..., 0] == first, order[..., 1], order[..., 0])
    return result


def predict(out, tr, dev, anchors, x, device):
    traces = {}
    for seed in c3.SEEDS:
        orders = {k: x['order_'+k+str(seed)] for k in ANCHORS}
        both = np.stack([order[..., 0] for order in orders.values()], -1)
        revised = {}
        for mode in FITS:
            key = mode+str(seed)
            model, traces[key] = fit(out, tr, anchors, mode, seed, device)
            base, revised[mode] = infer(model, dev, both, device)
            if mode == 'pair':
                revised['static'] = np.broadcast_to(base[..., None, :], revised[mode].shape)
                swapped = dict(dev, index=x['donors_space'])
                _, revised['pairSpace'] = infer(model, swapped, both, device)
        for key, values in revised.items():
            x['logit_'+key+str(seed)] = values
        for j, name in enumerate(ANCHORS):
            first = both[..., j]
            left = alternatives(dev['ids'], first)[0]
            second = rules(dev, first, orders)
            for arm, logits in revised.items():
                second[arm] = pick(logits[..., j, :], left)
            require(set(second) == set(ARMS), 'incomplete strategies')
            x['second_'+name+str(seed)] = np.stack([second[k] for k in ARMS], -1)
    return traces


def replay(ids, proof, first, second):
    """Only score the precommitted second address after an actual proxy miss."""
    left, same, other = alternatives(ids, first)
    require(proof.shape == ids.shape and proof.dtype == bool and not proof[ids < 0].any(),
            'invalid proxy evidence')
    initial = (first >= 0) & at(proof, first)
    paid = left.any(-1) & ~initial
    require(second.shape[:2] == first.shape and second.dtype.kind == 'i'
            and np.array_equal(second >= 0, np.broadcast_to(left.any(-1)[..., None], second.shape))
            and (second >= -1).all() and (second < ids.shape[-1]).all()
            and np.take_along_axis(left, np.maximum(second, 0), 2)[second >= 0].all(),
            'repeated or ineligible second address')
    chosen = np.maximum(second, 0)
    source = np.where(paid[..., None], np.take_along_axis(ids, chosen, 2), -1)
    hit = paid[..., None] & np.take_along_axis(proof, chosen, 2)
    return initial, paid, source, hit, same, other


def summary_row(scope, bins, first, paid, source, hits, same, other, proof, first_id, group):
    """Each action in scope spends one read plus exactly one on eligible misses."""
    spend = scope & paid
    recoverable = spend & bins['witnessed']
    by_class = {k: int((spend & b).sum()) for k, b in bins.items()}
    slot = first_id // native.TILES
    same_can = (proof & same).any(-1)
    other_can = (proof & other).any(-1)
    require(np.array_equal((same_can | other_can) & spend, recoverable), 'residual coverage')
    arms, paired = {}, {}
    for k, arm in enumerate(ARMS):
        new = hits[..., k]
        kept = source[..., k] // native.TILES == slot
        arms[arm] = dict(extra=int((spend & new).sum()),
                         total=int((scope & (first | new)).sum()),
                         same_reads=int((spend & kept).sum()),
                         same_hits=int((spend & new & kept).sum()),
                         changed_vs_H=int((spend & (source[..., k] != source[..., ARMS.index('H')])).sum()))
        if arm != 'pair':
            paired[arm] = c3.grouped_delta(hits[..., ARMS.index('pair')], new, recoverable, group)
    return dict(first_reads=int(scope.sum()), first_hits=int((first & scope).sum()),
                second_reads=int(spend.sum()), total_reads=int(scope.sum()+spend.sum()),
                residual=int(recoverable.sum()), second_by_class=by_class,
                same_only=int((spend & same_can & ~other_can).sum()),
                other_only=int((spend & other_can & ~same_can).sum()),
                both=int((spend & same_can & other_can).sum()),
                arms=arms, pair_vs=paired)


def score(out, x, y):
    labels, proof, support = y['labels'], y['proof'], y['witness']
    ids, group = x['ids'], x['group']
    active = x['mask'].any(-1)
    bins = dict(witnessed=support, missing=(labels == 'BLOCK') & ~support,
                free=active & (labels == 'FREE'), contact=(labels == 'CONTACT'))
    panel = {k: int(v.sum()) for k, v in bins.items()}
    require(panel == dict(witnessed=105, missing=34, free=617, contact=3)
            and np.array_equal(proof.any(-1), support)
            and np.array_equal(active, np.tile(native.USE, (23, 1)))
            and len(np.unique(group)) == 11, 'V11 old development panel')
    panel.update(actions=int(active.sum()), histories=len(group), groups=len(np.unique(group)))
    results, risks = {}, {}
    names = 'seed history group action truth any_support p_geo p_H queue_geo queue_H '.split()
    names += 'anchor first_id first_hit count same_count other_count paid2'.split()
    names += [arm+'_'+suffix for arm in ARMS for suffix in ('id', 'hit')]
    with (out/'requery.csv').open('x', newline='') as stream:
        rows = csv.writer(stream, lineterminator='\n')
        rows.writerow(names)
        for seed in c3.SEEDS:
            p = {k: x['risk_'+k+str(seed)] for k in ANCHORS}
            queue = {k: x['queue_'+k+str(seed)] for k in ANCHORS}
            for k in ANCHORS:
                require(np.array_equal(queue[k], c3.layer.schedule(p[k][..., None])[0][..., 0])
                        and (queue[k].sum(1) == 4).all(), 'risk queue drift')
                alarm = p[k] >= .5
                risks[k+str(seed)] = dict(
                    alerts={b: int((alarm & m).sum()) for b, m in bins.items()},
                    risk_brier=float(np.square(p[k][active]-(labels[active] == 'BLOCK')).mean()))
            for anchor in ANCHORS:
                key = anchor+str(seed)
                first = x['order_'+key][..., 0]
                first_id = at(ids, first)
                initial, paid, source, hit, same, other = replay(ids, proof, first, x['second_'+key])
                scopes = dict(all=active, queue_geo=queue['geo'], queue_H=queue['H'])
                result = {k: summary_row(m, bins, initial, paid, source, hit, same, other,
                                         proof, first_id, group) for k, m in scopes.items()}
                for k in ANCHORS:
                    alarm = p[k] >= .5
                    result['alarm_'+k] = dict(
                        unalerted_extra=((~alarm[..., None]) & hit).sum((0, 1)).tolist(),
                        missing_second=int((paid & alarm & bins['missing']).sum()),
                        missing_second_outside_105=int((paid & alarm & bins['missing']
                                                        & (group.astype(str) != '105')[:, None]).sum()))
                results[key] = result
                count = x['mask'].sum(-1)
                for i, j in np.argwhere(active):
                    row = [seed, i, group[i], j, labels[i, j], int(support[i, j]),
                           p['geo'][i, j], p['H'][i, j], int(queue['geo'][i, j]), int(queue['H'][i, j]),
                           anchor, first_id[i, j], int(initial[i, j]), count[i, j],
                           same[i, j].sum(), other[i, j].sum(), int(paid[i, j])]
                    for k in range(len(ARMS)):
                        row += [source[i, j, k], int(hit[i, j, k])]
                    rows.writerow(row)
    return dict(panel=panel, arms=ARMS, risk=risks, results=results,
                scope='V11 old development. One proxy read per selected address. '
                      'Compare within each fixed seed, first source and queue. '
                      'No actual movement, veto, clearance, or timing measurement.')


def run(out, root, parent, device):
    require(device in ('cpu', 'cuda') and torch.cuda.device_count() == int(device == 'cuda'),
            'explicit worker')
    train.settings(device)
    tr, dev = multi.inputs(root, root/'outputs'/missing.CACHE, missing.PIN)
    refine.verify_grid(tr)
    refine.verify_grid(dev)
    x = refine.locked(parent, dev)
    ref = native.targets(root, tr, 'train')
    active = tr['mask'].any(2)
    require((active.sum(1) == 22).all() and (tr['y'] == 1).sum() == 80
            and np.array_equal(tr['y'][active], ref['labels'][active] == 'BLOCK')
            and ref['witness'][active].sum() == 61 and np.array_equal(tr['proof'], ref['proof']),
            'training eligibility and supervision')
    anchors = training_anchors(tr['ids'])
    used, left = remaining(torch.as_tensor(tr['mask']), torch.as_tensor(anchors))
    proof = torch.as_tensor(tr['proof']).unsqueeze(-2)
    available = left.any(-1) & ~(used & proof).any(-1)
    positives = available & (left & proof).any(-1)
    require(positives.any(), 'no training misses with remaining support')
    config = dict(seeds=c3.SEEDS, fits=FITS, arms=ARMS, anchors=ANCHORS, device=device,
                  precision='float64', epochs=train.EPOCHS, batch=c3.BATCH, budget=multi.BUDGET,
                  optimizer='AdamW', learning_rate=.002, weight_decay=.01, clip=2.,
                  address_set=.12, conditional_weight=.5,
                  train_anchors='nominal top four plus best other slot if new',
                  actions=int(active.sum()), support=61, risk=80,
                  training_misses=int(available.sum()), recoverable_misses=int(positives.sum()),
                  recoverable_actions=int(positives.any(-1).sum()),
                  loss_columns=['total', 'first', 'conditional', 'gradient_norm'])
    print('config', config, flush=True)
    cfg = dump(out/'config.json', config)
    traces = predict(out, tr, dev, anchors, x, device)
    del tr, dev
    path = out/'predictions.npz'
    receipt = dict(cache=missing.PIN, parent=refine.PIN, inputs=multi.INPUTS,
                   seeds=c3.SEEDS, config=cfg, device=device, gpu=train.memory(device),
                   script=digest(__file__), training=dump(out/'training.json', traces),
                   predictions=multi.save(path, x))
    seal = dump(out/'seal.json', receipt)
    print('sealed', seal, flush=True)
    x = multi.read(path, receipt['predictions'])
    y = native.targets(root, x, 'dev')
    summary = score(out, x, y)
    done = dict(receipt, seal=seal, private=multi.save(out/'private.npz', y),
                summary=dump(out/'summary.json', summary),
                files={'requery.csv': digest(out/'requery.csv')},
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('done.json', dump(out/'done.json', done), flush=True)


if __name__ == '__main__':
    dst, project, folder, worker = sys.argv[1:]
    run(Path(dst), Path(project), Path(folder), worker)
