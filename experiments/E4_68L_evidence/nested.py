"""L2. Fit six disjoint training banks, so teaching examples are unseen even by G4."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68G_relations import align
from experiments.E4_68G_relations.frozen import common_inputs
from experiments.E4_68G_relations.learn import f, replies, loss, inputs, setup
from experiments.E4_68J_evidence.model import Evidence, ARMS
from experiments.E4_68J_evidence import evaluate as e
from experiments.E4_68K_relations.ledger import FIELD
from experiments.E4_68K_relations.extract import records
from experiments.E4_68K_relations.readout import local_features, summarize

PAIRS = tuple(combinations(range(4), 2))
LINK = '8ced2a0b2dee29350273e6714b370b01912d966d2f740456e4278fe10866e733'
REPLIES = 'b9ecdedd6447af9be123d4eb55e8d901ce2ded1e0a41ad30920585c17147008d'


def training(exclude):
    assert tuple(exclude) in PAIRS
    i = np.arange(39)
    return i[~np.isin(i//3 % 4, exclude)]


def refit(train, observations, bank, target, reply, seed, split):
    """The G4 optimizer, exposure and supervision; partition is explicit here."""
    device = bank.device
    torch.manual_seed(seed)
    ids = torch.as_tensor(train, device=device)
    labels = f.supervision(target, train, device)
    y = labels[0].cpu().numpy().astype(bool)
    labels += (torch.as_tensor(replies(reply, train, y), device=device),)
    net = Evidence(ARMS['replay']).to(device)
    with torch.no_grad():
        net.reply.bias.copy_(torch.logit(labels[-1].float().mean((0, 1, 2)), eps=1.e-6))
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    rng = np.random.default_rng(seed+split)
    trace = []
    for epoch in range(f.EPOCHS):
        parts = []
        for batch in np.array_split(rng.permutation(len(train)//3), 3):
            local = torch.as_tensor((batch[:, None]*3+np.arange(3)).ravel(), device=device)
            rows = ids[local]
            x = tuple(v.index_select(0, rows) for v in observations)
            z = tuple(v.index_select(0, local) for v in labels)
            opt.zero_grad(set_to_none=True)
            value, log = loss(net(bank.index_select(0, rows), x)[:6], z, 'early')
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            parts.append(log)
        trace.append(torch.stack(parts).mean(0).tolist())
    f.check(np.isfinite(trace).all(), 'training')
    return net.eval(), trace


def compact(data, valid, ids):
    """Keep all K motion-conditioned expectations, plus addressable measured-tile votes."""
    features = local_features(data, data, valid[:, None])
    pooled = summarize(data['site'], features, 'linked')
    address = (ids + 4*f.N)[:, None].expand(-1, 34, -1)
    small = {k: data[k].gather(-1, address).double().cpu().numpy()
             for k in ('site', 'vote', 'pair')}
    small.update(risk=data['risk'].double().cpu().numpy(), pooled=pooled)
    for v in small.values():
        f.check(np.isfinite(v).all(), 'compact record')
    return small


@torch.no_grad()
def collect(net, common, edges, bank, public):
    items = []
    for chunk in np.array_split(np.arange(39), 5):
        ids = torch.as_tensor(chunk, device=bank.device)
        data = records(net, bank[ids], tuple(v[ids] for v in common),
                       tuple(v[ids] for v in edges), public['motion'][ids])
        items.append(compact(data, public['valid'][ids], public['ids'][ids]))
    return {k: np.concatenate([it[k] for it in items]) for k in items[0]}


def maps(bank, prep, answer, out, files):
    device = bank.device
    with np.load(prep/'public.npz') as p:
        z, valid = f.arrays(p, device)[:2]
    z, valid = z[:, align.TAPS].flatten(2), valid[:, align.TAPS].flatten(2)
    addr, dx, dy = align.window(device)
    pairs = [align.make_edges(h, d, m, addr, dx, dy) for h, d, m in zip(bank, z, valid, strict=True)]
    edges = torch.cat([x for x, _ in pairs]).view(-1, align.K, align.DIM)
    ok = torch.cat([v for _, v in pairs]).view(-1, align.K)
    del pairs
    addr = addr.repeat(39*5, 1)
    f.check(torch.isfinite(edges).all(), 'pair inputs')
    result = []
    for j, split in enumerate(PAIRS):
        train = training(split)
        model, losses, null = align.fit(edges, ok, answer, addr, train, True)
        result.append(align.predict(model, edges, ok, addr))
        save(out, f'link_{j}.pt', model, losses, train, files, null=null, seed=6804)
    return result


def save(out, name, model, losses, train, files, **cfg):
    with (out/name).open('xb') as fp:
        torch.save(dict(state=model.state_dict(), train=train.tolist(), losses=losses, **cfg), fp)
    files[name] = f.sha(out/name)


def main(out, prep, cap, target, truth, reply, field):
    device = setup()
    info = inputs(prep, cap)
    f.check(f.sha(target) == e.TARGET and f.sha(truth) == LINK and f.sha(reply) == REPLIES
            and f.sha(field/'done.json') == FIELD, 'registered train inputs')
    pins = json.loads((field/'done.json').read_bytes())
    f.check(f.sha(field/'public.npz') == pins['files']['public.npz'], 'field')
    with np.load(field/'public.npz') as z:
        public = {k: torch.as_tensor(z[k], device=device) for k in ('valid','motion','ids')}
    with np.load(truth) as data:
        answer = torch.as_tensor(data['labels'], device=device)
    bank = f.hidden(cap, info['index'], device)
    files = {}
    fold_maps = maps(bank, prep, answer, out, files)
    common, _ = common_inputs(prep, device)
    splits = []
    for j, (split, edges) in enumerate(zip(PAIRS, fold_maps, strict=True)):
        train = training(split)
        splits.append(dict(exclude=split, train=train.tolist()))
        for seed in f.SEEDS:
            net, losses = refit(train, (*common, *edges), bank, target, reply, seed, 4+j)
            save(out, f'g4_{j}_{seed}.pt', net, losses, train, files, seed=seed, exclude=split)
            pred = collect(net, common, edges, bank, public)
            f.write(out, f'inner_{j}_{seed}', pred, files)
            print('omitted', split, seed, len(train), losses[-1], flush=True)
    e.seal(out, files=files, splits=splits, target=e.TARGET, link=LINK, replies=REPLIES,
           field=FIELD, public=info['public'], capture=f.sha(cap/'done.json'), seeds=f.SEEDS,
           epochs=f.EPOCHS, peak=torch.cuda.max_memory_allocated(),
           reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
