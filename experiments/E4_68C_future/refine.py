"""Post-C3 V11 localization only. No new risk fit, physical veto, or execution.

    python -B -m experiments.E4_68C_future.refine OUT ROOT C68TRANS1_RUN cuda

One latent distribution per old address, queried by different sweep weights.
Its bins are a model of address support, not supervised physical depth.
"""
import csv
from pathlib import Path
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
from . import transfer as c3


PIN = '31b3930ba43966ed0622430804ad496b66e329155786afab4e849182a3e958d4'
QUEUES = ('geo', 'H', 'plain')
FITS = ('rayH', 'rayGeo', 'rayPlain')
SITES = (*QUEUES, *FITS, 'raySpace')
LENGTH_ATOL = 1.e-5  # metres, V11 admission convention
CONTRAST = .15


def verify_grid(x):
    for i in range(len(x['keys'])):
        c3.compact_ids(x, i)
        real = x['mask'][i]
        geo = x['geo'][i][real]
        source = x['index'][i][real]
        _, first, inverse = np.unique(source, return_index=True, return_inverse=True)
        q = geo[:, 16:]
        require(np.array_equal(geo[:, :16], geo[first, :16][inverse]) and q.shape[1] == 80
                and (q >= 0).all() and (q <= 1).all() and q.any(1).all(),
                'one camera descriptor per source, nonempty nominal queries')


def pair_indices(x, proof):
    """A pair is one measured hit and one non-hit at the same nominated cell.

    Only movements of equal length within the V11 tolerance enter. Even identical
    nominal queries with disagreeing labels are retained and counted.
    """
    mask, ids = x['mask'], x['ids']
    require(proof.shape == mask.shape and proof.dtype == bool and not (proof & ~mask).any(),
            'supervision outside shortlist')
    pairs, identical, cells = [], 0, 0
    for i in range(len(ids)):
        length = np.linalg.norm(x['moves'][i], axis=1)
        same = np.abs(length[:, None]-length[None]) <= LENGTH_ATOL
        rows, sources = [], set()
        for a, k in np.argwhere(proof[i]):
            cell = ids[i, a, k]
            b, j = np.where(same[a, :, None] & (ids[i] == cell) & mask[i] & ~proof[i])
            if not len(b):
                continue
            require((b != a).all(), 'same movement in pair')
            sources.add(int(cell))
            q = x['geo'][i, a, k, 16:]
            identical += int((x['geo'][i, b, j, 16:] == q).all(1).sum())
            rows.extend(zip(np.full(len(b), a*ids.shape[2]+k), b*ids.shape[2]+j, strict=True))
        pairs.append(np.asarray(rows, dtype=np.int64).reshape(-1, 2))
        cells += len(sources)
    return pairs, dict(pairs=sum(map(len, pairs)), identical_queries=identical, cells=cells,
                       histories=sum(bool(len(a)) for a in pairs), per_history=list(map(len, pairs)))


def overlap_logits(latent, query, mask):
    """Exact log odds of sum_d softmax(latent)_d * query_d. Last bin has no hit."""
    mass = F.pad(query, (0, 1))
    # Balance only excluded padding so neither logsumexp reduces all minus infinity.
    mass = mass.masked_fill(~mask[..., None], .5)
    yes = torch.logsumexp(latent+mass.log(), -1)
    no = torch.logsumexp(latent+torch.log1p(-mass), -1)
    return yes-no


class RayReader(nn.Module):
    def __init__(self, geo_only=False, width=24):
        super().__init__()
        self.geo_only = geo_only
        self.register_buffer('centre', torch.zeros(2, 2048))
        self.register_buffer('scale', torch.ones(2, 1))
        self.layers = nn.ModuleList(nn.Linear(2048, width) for _ in range(2))
        self.visual = nn.Sequential(nn.Linear(3*width, width), nn.SiLU())
        self.camera = nn.Linear(16, width)
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 81))

    def forward(self, h, index, geo, mask):
        z = (h-self.centre)/self.scale
        if self.geo_only:
            z = torch.zeros_like(z)
        a, b = (proj(z[:, :, j]) for j, proj in enumerate(self.layers))
        v = self.visual(torch.cat((a, b, b-a), -1))
        local = v[torch.arange(len(h), device=h.device)[:, None, None], index]
        # Only the final contraction sees a movement. Repeated sites in a
        # history have identical camera fields, verified before training.
        latent = self.read(local+self.camera(geo[..., :16]))
        return overlap_logits(latent, geo[..., 16:], mask)


def objective(score, proof, mask, pairs, contrast):
    base = address_loss(score, proof, mask)
    # Pool actual pairs in the minibatch. A history with no pair retains
    # the full address loss. Do not impute a comparison for it.
    values = torch.cat([row.flatten()[ij] for row, ij in zip(score, pairs, strict=True)])
    diff = F.softplus(values[:, 1]-values[:, 0]).sum()/max(1, len(values))
    total = base+CONTRAST*diff if contrast else base
    return total, torch.stack((base, diff)).detach()


def batch(x, rows, device):
    return {k: v for k, v in train.batch(x, rows, device).items() if k in ('h', 'index', 'geo', 'mask')}


def fit(out, x, pairs, mode, seed, device):
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = np.arange(len(x['keys']))
    model = RayReader(geo_only=mode == 'rayGeo').double().to(device)
    mu, scale = train.statistics(x, rows)
    model.centre.copy_(torch.from_numpy(mu))
    model.scale.copy_(torch.from_numpy(scale))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    data = batch(x, rows, device)
    target = torch.as_tensor(x['proof'], device=device)
    indices = [torch.as_tensor(ij, device=device) for ij in pairs]
    trace = []
    for epoch in range(train.EPOCHS):
        order = rng.permutation(rows)
        losses = []
        for j in range(0, len(rows), c3.BATCH):
            ids = order[j:j+c3.BATCH]
            take = torch.as_tensor(ids, device=device)
            part = {k: v.index_select(0, take) for k, v in data.items()}
            opt.zero_grad(set_to_none=True)
            loss, stats = objective(model(**part), target[take], part['mask'],
                                    [indices[i] for i in ids], mode != 'rayPlain')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(torch.cat((loss.detach()[None], stats, norm[None])))
        row = torch.stack(losses).mean(0).cpu().tolist()
        require(np.isfinite(row).all(), 'ray reader losses')
        trace.append(row)
        if epoch in (0, 5, 11, 17, train.EPOCHS-1):
            print(mode, seed, epoch+1, row, time.monotonic()-start, flush=True)
    path = out/(mode+str(seed)+'.pt')
    with path.open('xb') as f:
        torch.save(dict(mode=mode, seed=seed, epochs=train.EPOCHS, model=model.state_dict()), f)
    pin = digest(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    deployed = RayReader(geo_only=state['mode'] == 'rayGeo').double()
    deployed.load_state_dict(state['model'])
    deployed.to(device).eval()
    for key, value in model.state_dict().items():
        require(torch.equal(value, deployed.state_dict()[key]) and torch.isfinite(value).all(),
                'checkpoint mismatch')
    return deployed, dict(weights=pin, losses=trace, seconds=time.monotonic()-start,
                          parameters=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def infer(model, x, device):
    values = []
    rows = np.arange(len(x['keys']))
    for i in range(0, len(rows), c3.BATCH):
        inputs = batch(x, rows[i:i+c3.BATCH], device)
        scores = model(**inputs)
        reverse = {k: v if k == 'h' else v.flip(1) for k, v in inputs.items()}
        torch.testing.assert_close(scores, model(**reverse).flip(1), rtol=1.e-10, atol=1.e-11)
        values.append(scores.cpu().numpy())
    result = np.concatenate(values)
    require(np.isfinite(result).all(), 'ray scores')
    order = np.argsort(np.where(x['mask'], -result, np.inf), axis=2, kind='stable')[..., :4]
    order = np.where(np.arange(4) < x['mask'].sum(2, keepdims=True), order, -1)
    multi.check_order(order, x['mask'])
    return result, order


def locked(folder, dev):
    """C3 blind predictions only. Do not open the old outcome archive or summary."""
    receipt = native._receipt(folder, PIN, 'done.json')
    require(receipt['cache'] == missing.PIN and receipt['inputs'] == multi.INPUTS
            and receipt['seeds'] == list(c3.SEEDS) and receipt['script'] == digest(c3.__file__),
            'C3 parent receipt')
    original = multi.read(folder/'predictions.npz', receipt['predictions'])
    result = {}
    for k in (*multi.FIELDS, 'moves', 'mask'):
        require(np.array_equal(original[k], dev[k]), 'parent alignment '+k)
        result[k] = original[k]
    for name in QUEUES:
        for seed in c3.SEEDS:
            key = name+str(seed)
            p, order = original['risk_'+key], original['order_'+key]
            multi.check_order(order, dev['mask'])
            result['risk_'+key] = p
            result['queue_'+key] = layer.schedule(p[..., None])[0][..., 0]
            result['order_'+key] = order
    shifted = original['donors_space']
    for i in range(len(dev['keys'])):
        mapping = c3.permutations(c3.compact_ids(dev, i))['space']
        require(np.array_equal(mapping[dev['index'][i]], shifted[i]), 'spatial donors')
    result['donors_space'] = shifted
    return result


def local_accuracy(logits, pairs):
    rows = np.concatenate([row.ravel()[ij] for row, ij in zip(logits, pairs, strict=True)])
    return dict(correct=int((rows[:, 0] > rows[:, 1]).sum()),
                ties=int((rows[:, 0] == rows[:, 1]).sum()))


def score(out, x, y, dev):
    labels, proof, support, group = y['labels'], y['proof'], y['witness'], x['group']
    active = x['mask'].any(-1)
    block = labels == 'BLOCK'
    missing_block = block & ~support
    bins = dict(missing=missing_block, witnessed=support, free=active & (labels == 'FREE'),
                contact=labels == 'CONTACT')
    panel = {k: int(v.sum()) for k, v in bins.items()}
    require(panel == dict(missing=34, witnessed=105, free=617, contact=3)
            and np.array_equal(proof.any(-1), support) and np.array_equal(dev['ids'], x['ids']),
            'V11 old development')
    pairs, panel['local'] = pair_indices(dev, proof)
    panel.update(histories=len(group), groups=len(np.unique(group)), actions=int(active.sum()),
                 queue_budget=4*len(group), swapped=int((x['donors_space'] != dev['index']).sum()))
    single, cross, paired, queues = {}, {}, {}, {}
    with (out/'nominations.csv').open('x', newline='') as f, (out/'queues.csv').open('x', newline='') as g:
        site_csv = csv.writer(f, lineterminator='\n')
        queue_csv = csv.writer(g, lineterminator='\n')
        site_csv.writerow('arm history group action truth any_support first_id first_proof four_proof'.split())
        queue_csv.writerow('arm history group action p alert selected'.split())
        for seed in map(str, c3.SEEDS):
            outcomes = {}
            for name in SITES:
                key = name+seed
                order = x['order_'+key]
                multi.check_order(order, x['mask'])
                hit = (order >= 0) & np.take_along_axis(proof, np.maximum(order, 0), 2)
                first, four = hit[..., 0], hit.any(2)
                outcomes[name] = dict(first=first, four=four)
                single[key] = dict(first=int(first.sum()), four=int(four.sum()))
                if name not in QUEUES:
                    single[key]['local'] = local_accuracy(x['site_'+key], pairs)
                for i, j in np.argwhere(active):
                    site_csv.writerow([key, i, group[i], j, labels[i, j], int(support[i, j]),
                                       x['ids'][i, j, order[i, j, 0]], int(first[i, j]), int(four[i, j])])
            for name in QUEUES:
                key = name+seed
                p, q = x['risk_'+key], x['queue_'+key]
                alarm = p >= .5
                require(np.array_equal(q, layer.schedule(p[..., None])[0][..., 0])
                        and (q.sum(1) == 4).all(), 'frozen queues')
                queues[key] = dict(eligible=int((q & support).sum()),
                                   alert={k: int(alarm[m].sum()) for k, m in bins.items()},
                                   risk_brier=float(np.square(p[active]-block[active]).mean()))
                for i, j in np.argwhere(active):
                    queue_csv.writerow([key, i, group[i], j, p[i, j], int(alarm[i, j]), int(q[i, j])])
                cross[key] = {}
                for site, result in outcomes.items():
                    first = result['first']
                    cross[key][site] = dict(hit=int((q & first).sum()),
                                            queued_unalerted=int((q & first & ~alarm).sum()),
                                            all_unalerted=int((first & ~alarm).sum()))
                    if name == 'geo':
                        result['queued'] = q & first
            for name in SITES:
                if name != 'rayH':
                    paired['rayH_vs_'+name+seed] = {
                        k: c3.grouped_delta(a, outcomes[name][k], support, group)
                        for k, a in outcomes['rayH'].items()}
    return dict(panel=panel, queues=queues, sites=single, cross=cross, paired=paired,
                scope='Post-C3 V11 development localization. Four allocations per history, one site each. '
                      'Unalerted all-action hits are hypothetical, not additional paid checks.')


def run(out, root, folder, device):
    require(device in ('cpu', 'cuda') and torch.cuda.device_count() == int(device == 'cuda'),
            'explicit worker')
    train.settings(device)
    tr, dev = multi.inputs(root, root/'outputs'/missing.CACHE, missing.PIN)
    verify_grid(tr)
    verify_grid(dev)
    x = locked(folder, dev)
    require((tr['mask'].any(2).sum(1) == 22).all() and (tr['y'] == 1).sum() == 80
            and np.array_equal(tr['proof'], native.targets(root, tr, 'train')['proof']),
            'training binding')
    pairs, counts = pair_indices(tr, tr['proof'])
    cfg = dict(seeds=c3.SEEDS, fits=FITS, queues=QUEUES, sites=SITES, batch=c3.BATCH,
               epochs=train.EPOCHS, device=device, precision='float64', budget=multi.BUDGET,
               optimizer='AdamW', learning_rate=.002, weight_decay=.01, clip=2.,
               address_set=.12, contrast=CONTRAST, length_atol_m=LENGTH_ATOL, local=counts,
               loss_columns=['total', 'address', 'paired', 'gradient_norm'])
    print('config', cfg, flush=True)
    config = dump(out/'config.json', cfg)
    traces = {}
    for seed in c3.SEEDS:
        for mode in FITS:
            key = mode+str(seed)
            model, traces[key] = fit(out, tr, pairs, mode, seed, device)
            x['site_'+key], x['order_'+key] = infer(model, dev, device)
            if mode == 'rayH':
                shift = 'raySpace'+str(seed)
                wrong = dict(dev, index=x['donors_space'])
                x['site_'+shift], x['order_'+shift] = infer(model, wrong, device)
    del tr
    path = out/'predictions.npz'
    receipt = dict(cache=missing.PIN, parent=PIN, inputs=multi.INPUTS, config=config,
                   device=device, gpu=train.memory(device), script=digest(__file__),
                   training=dump(out/'training.json', traces), predictions=multi.save(path, x))
    seal = dump(out/'seal.json', receipt)
    print('sealed', seal, flush=True)
    x = multi.read(path, receipt['predictions'])
    y = native.targets(root, x, 'dev')
    summary = score(out, x, y, dev)
    done = dict(receipt, seal=seal, private=multi.save(out/'private.npz', y),
                summary=dump(out/'summary.json', summary),
                files={k: digest(out/k) for k in ('nominations.csv', 'queues.csv')})
    print('done.json', dump(out/'done.json', done), flush=True)


if __name__ == '__main__':
    dst, project, parent, worker = sys.argv[1:]
    run(Path(dst), Path(project), Path(parent), worker)
