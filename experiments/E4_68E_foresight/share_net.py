"""V11 proxy reply readout. Training labels never enter forward or infer."""
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_67C11_value.intake import digest
from experiments.E4_67C24_reader import native, train
from experiments.E4_67C24_reader.model import address_loss
from experiments.E4_68B_value import missing
from experiments.E4_68C_future import refine, transfer as c3
from wms.safemove import require


FITS = ('shared', 'local', 'sharedGeo')
COEFFICIENT = .12


class ValueReader(nn.Module):
    """Estimate a positive *reply* for each physically eligible action-site pair."""
    def __init__(self, mode, channels=2048, width=24):
        super().__init__()
        require(mode in FITS, 'share fit')
        self.mode = mode
        self.register_buffer('centre', torch.zeros(2, channels))
        self.register_buffer('scale', torch.ones(2, 1))
        self.layers = nn.ModuleList(nn.Linear(channels, width) for _ in range(2))
        self.visual = nn.Sequential(nn.Linear(3*width, width), nn.SiLU())
        self.site = nn.Linear(96+4, width)
        self.move = nn.Linear(5, width)
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                  nn.SiLU(), nn.Linear(width, 1))

    def forward(self, h, index, geo, segment, moves, mask):
        x = (h-self.centre)/self.scale
        if self.mode == 'sharedGeo':
            x = torch.zeros_like(x)
        a, b = (proj(x[:, :, i]) for i, proj in enumerate(self.layers))
        visual = self.visual(torch.cat((a, b, b-a), -1))
        v = visual[torch.arange(len(h), device=h.device)[:, None, None], index]
        site = self.site(torch.cat((geo, segment), -1))
        motion = torch.cat((moves, moves.norm(dim=-1, keepdim=True), F.normalize(moves, dim=-1)), -1)
        state = v+site+self.move(motion).unsqueeze(-2)
        return self.read(state).squeeze(-1).masked_fill(~mask, 0.)


def counts(values, index, mask, size):
    """Sum over all actions at the same local address. Padding index 0 has no vote."""
    weights = values.masked_fill(~mask, 0.).flatten(1)
    return values.new_zeros(len(values), size).scatter_add(1, index.flatten(1), weights)


def objective(score, proof, mask, index, size, use_value):
    """Supervise the distribution of first-read yield within one history.

    Each positive reply counts once at its address. A history with no observed
    positive still trains local proxy prediction but defines no target distribution.
    """
    local = address_loss(score, proof, mask)
    predicted = counts(score.sigmoid(), index, mask, size)
    target = counts(proof.to(score.dtype), index, mask, size)
    n = target.sum(1, keepdim=True)
    log_mass = predicted.clamp_min(torch.finfo(predicted.dtype).tiny).log()
    loss = -(log_mass.log_softmax(1)*target/n.clamp_min(1)).sum()/(n > 0).sum().clamp_min(1)
    total = local+COEFFICIENT*loss if use_value else local
    return total, torch.stack((local, loss)).detach()


def fit(out, tr, mode, seed, device):
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = np.arange(len(tr['keys']))
    model = ValueReader(mode).double().to(device)
    mu, scale = train.statistics(tr, rows)
    model.centre.copy_(torch.from_numpy(mu))
    model.scale.copy_(torch.from_numpy(scale))
    data = train.batch(tr, rows, device)
    proof = torch.as_tensor(tr['proof'], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    trace = []
    for epoch in range(train.EPOCHS):
        order = rng.permutation(rows)
        losses = []
        for j in range(0, len(rows), c3.BATCH):
            take = torch.as_tensor(order[j:j+c3.BATCH], device=device)
            part = {k: v.index_select(0, take) for k, v in data.items()}
            opt.zero_grad(set_to_none=True)
            loss, stats = objective(model(**part), proof[take], part['mask'], part['index'],
                                    part['h'].shape[1], mode != 'local')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(torch.cat((loss.detach()[None], stats, norm[None])))
        row = torch.stack(losses).mean(0).cpu().tolist()
        require(np.isfinite(row).all(), 'nonfinite share training')
        trace.append(row)
        if epoch in (0, 5, 11, 17, train.EPOCHS-1):
            print(mode, seed, epoch+1, row, time.monotonic()-start, flush=True)
    path = out/(mode+str(seed)+'.pt')
    with path.open('xb') as f:
        torch.save(dict(mode=mode, seed=seed, epochs=train.EPOCHS, model=model.state_dict()), f)
    pin = digest(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    deployed = ValueReader(state['mode']).double()
    deployed.load_state_dict(state['model'])
    deployed.to(device).eval()
    for key, value in model.state_dict().items():
        require(torch.equal(value, deployed.state_dict()[key]) and torch.isfinite(value).all(),
                'share checkpoint mismatch')
    return deployed, dict(weights=pin, losses=trace, seconds=time.monotonic()-start,
                          parameters=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def infer(model, dev, device, frozen=False):
    rows = np.arange(len(dev['keys']))
    sites, risks = [], []
    for i in range(0, len(rows), c3.BATCH):
        data = (c3.batch if frozen else train.batch)(dev, rows[i:i+c3.BATCH], device)
        if frozen:
            risk, logits, _ = model(**data)
            risks.append(risk.cpu().numpy())
        else:
            logits = model(**data)
            reverse = {k: v if k == 'h' else v.flip(1) for k, v in data.items()}
            torch.testing.assert_close(logits, model(**reverse).flip(1), rtol=1.e-10, atol=1.e-11)
        sites.append(logits.cpu().numpy())
    site = np.concatenate(sites)
    require(np.isfinite(site).all() and site.dtype == np.float64, 'share logits')
    if frozen:
        return site, missing.sigmoid(np.concatenate(risks))
    return site


def predict(out, parent, tr, dev, x, device):
    """Reopen approved C3 checkpoints to recover all logits absent from the top-4 file."""
    receipt = native._receipt(parent, refine.PIN, 'done.json')
    path = parent/'training.json'
    require(digest(path) == receipt['training'], 'C3 training receipt')
    weights = json.loads(path.read_bytes())
    keep = dev['mask']
    active = keep.any(-1)
    trace = {}
    for seed in c3.SEEDS:
        for name in ('H', 'geo'):
            key = name+str(seed)
            model = c3.load(parent/(key+'.pt'), weights[key]['weights'], device)
            site, risk = infer(model, dev, device, frozen=True)
            np.testing.assert_allclose(risk[active], x['risk_'+key][active], atol=1.e-11, rtol=1.e-10)
            top = np.argsort(np.where(keep, -site, np.inf), axis=2, kind='stable')[..., :4]
            top = np.where(np.arange(4) < keep.sum(-1, keepdims=True), top, -1)
            require(np.array_equal(top, x['order_'+key]), 'C3 source order mismatch')
            x['logit_'+key] = site
        for name in FITS:
            key = name+str(seed)
            model, trace[key] = fit(out, tr, name, seed, device)
            x['logit_'+key] = infer(model, dev, device)
            if name == 'shared':
                shifted = dict(dev, index=x['donors_space'])
                x['logit_space'+str(seed)] = infer(model, shifted, device)
    return trace
