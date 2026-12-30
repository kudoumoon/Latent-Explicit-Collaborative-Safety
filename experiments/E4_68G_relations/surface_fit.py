"""Fit G9 on training parents. Fold-held replies may enter only the paid update.

python -B -m experiments.E4_68G_relations.surface_fit OUT ROOT PREP CAP TARGET MAPPER OBSERVED
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68F_relations import relook
from .compare import PUBLIC, TARGET
from .learn import f, prior as static_prior
from .links import inputs, setup
from .frozen import checkpoint
from .mapped import same_fold
from .shared_points import load_train_points, point_loss
from .surface import ARMS, POSTS, Surface, merge_reply, view, warning, RADIUS
from .surface_reply import TICKETS

OBSERVATIONS = '2a3a028ad4ff8d9480d7f241b628bba8991bba55924f820f17bc43fcc55fc12e'
MAPPER = 'af39ba4ce67f2c2ca7135578fba59344c7c251a99dfd0237958781840c28eca8'


def read_service(folder, policy='geometry'):
    f.check(f.sha(folder/'done.json') == OBSERVATIONS, 'response seal')
    meta = json.loads((folder/'done.json').read_bytes())
    file = folder/('paid_'+policy+'.npz')
    f.check(meta['tickets'] == TICKETS and meta['public'] == PUBLIC and
            f.sha(file) == meta['files'][file.name], 'paid service hash')
    with np.load(file) as q:
        ids, actual = q['ids'], q['observed']
    f.check(ids.shape == (39, 4) and actual.shape == (39, 4, 7) and
            ((ids >= 0) & (ids < f.N)).all() and (np.diff(np.sort(ids), axis=1) > 0).all()
            and np.isfinite(actual).all() and ((actual[..., 6] >= 0) & (actual[..., 6] <= 1)).all(),
            'paid service fields')
    return ids, actual


def service(folder, selected, device, policy='geometry'):
    ids, actual = read_service(folder, policy)
    return (torch.as_tensor(ids[selected], dtype=torch.long, device=device),
            torch.as_tensor(actual[selected], dtype=torch.float32, device=device))


def geometry_addresses(data):
    """Public pre-query policy. This never opens a paid or scoring file."""
    y, x = np.divmod(np.arange(f.N), 52)
    result = []
    for z, k, bank in zip(data['z'], data['k'], data['action'], strict=True):
        bases = relook.motion_basis(bank)
        rays = relook.rays(12*x+6, 12*y+6, k, bases)
        hints = relook.priorities(z[relook.FRAMES].reshape(3, -1), rays, bank @ bases,
                                 np.zeros(34), np.zeros((34, f.N)))
        picked = []
        for _ in range(4):
            picked.append(relook.choose('geometry', hints, picked, None, None)[0])
        result.append(picked)
    return np.asarray(result)


def training(folder, target, train, fold, device, addresses):
    expected, files = f.fold_ids(fold)[0], []
    f.check(np.array_equal(expected, train) and f.sha(folder/'done.json') == OBSERVATIONS,
            'training histories')
    meta = json.loads((folder/'done.json').read_bytes())
    for h in train:
        path = folder/f'obs_{h:02d}.npz'
        f.check(f.sha(path) == meta['files'][path.name], 'training response')
        with np.load(path) as item:
            files.append(item['response'])
    labels = np.stack(files)
    with np.load(target) as t:
        y = t['y'][train]
    ids = torch.as_tensor(addresses[train], dtype=torch.long, device=device)
    dense = torch.as_tensor(labels, dtype=torch.float32, device=device)
    reply = dense.gather(1, ids[..., None].expand(-1, -1, 7))
    return torch.as_tensor(y, device=device, dtype=torch.float32), dense, ids, reply


def reply_loss(prediction, actual):
    coverage = F.mse_loss(prediction[..., 6], actual[..., 6])
    available = actual[..., 6] > 0
    flow = F.smooth_l1_loss(prediction[..., :6]/RADIUS, actual[..., :6]/RADIUS,
                            reduction='none').mean(-1)
    f.check(available.any(), 'no measured vectors in training batch')
    return .5*(coverage+(flow*available).sum()/available.sum())


def batch_loss(model, obs, h, edges, labels, points, parents):
    state, expected = model.encode(obs, h, edges)
    y, dense, ids, observed = labels
    prior = model.knots(obs, state, expected)
    raw, distance, anchor = warning(obs, prior)
    paid = merge_reply(expected, ids, observed, 'measured')
    after, _, _ = warning(obs, model.knots(obs, state, paid), anchor)
    changes = [point_loss(distance[3*j:3*j+3], points[int(g)]) for j, g in enumerate(parents)]
    single, double = torch.stack([torch.stack(pair) for pair in changes]).mean(0)
    before_bce = F.binary_cross_entropy_with_logits(raw, y)
    after_bce = F.binary_cross_entropy_with_logits(after, y)
    event = reply_loss(expected, dense)
    objective = .5*(before_bce+after_bce)+single+event
    if model.mode != 'single':
        objective = objective+double
    return objective, torch.stack((before_bce, after_bce, single, double, event)).detach()


def ticket_mass(distance, obs, ids):
    weights = (-distance/RADIUS).masked_fill(~obs.valid[:, None, -1], -torch.inf).softmax(-1)
    return weights.gather(-1, ids[:, None, :].expand(-1, distance.size(1), -1)).sum(2)


def validate_change(obs, ids, prior_motion, after_motion, before, after, q0, q1):
    """A changed destination cannot modify any other local event."""
    bought = torch.zeros_like(obs.valid[:, -1]).scatter(1, ids, True)
    f.check(torch.equal(prior_motion[~bought], after_motion[~bought]), 'unpaid state changed')
    f.check(((q0 < 1.) & (q1 < 1.)).all(), 'empty unpurchased complement')
    expected = torch.log1p(-q0) - torch.log1p(-q1)
    error = ((after-before)-expected).abs().max()
    f.check(error < 1.e-5, 'mass balance')
    return error.item()


@torch.no_grad()
def prequery(model, obs, h, edges):
    model.eval()
    state, forecast = model.encode(obs, h, edges)
    motion = model.knots(obs, state, forecast)
    r = warning(obs, motion)[0]
    return {k: v.cpu().numpy() for k, v in dict(state=state, forecast=forecast, motion=motion,
                                                risk=r.sigmoid()).items()}


@torch.no_grad()
def predict(model, obs, frozen, ids, reply):
    state, forecast, motion = (frozen[k] for k in ('state', 'forecast', 'motion'))
    f.check(torch.equal(model.knots(obs, state, forecast), motion), 'unsealed pre-query nodes')
    r, before, anchor = warning(obs, motion)
    f.check(torch.equal(r.sigmoid(), frozen['risk']), 'unsealed pre-query risks')
    q0 = ticket_mass(before, obs, ids)
    values = dict(risk=r.sigmoid(), motion=motion, forecast=forecast, q0=q0)
    errors = []
    for kind in POSTS:
        response = merge_reply(forecast, ids, reply, kind)
        curve = model.knots(obs, state, response)
        logit, distance, _ = warning(obs, curve, anchor)
        q1 = ticket_mass(distance, obs, ids)
        errors.append(validate_change(obs, ids, motion, curve, r, logit, q0, q1))
        values[kind] = logit.sigmoid()
        if kind == 'measured':
            values.update(measured_motion=curve, q1=q1,
                          common=(r+(logit-r).mean(1, keepdim=True)).sigmoid())
    return {k: x.cpu().numpy() for k, x in values.items()}, max(errors)


def selected(bank, ids, mode):
    return None if mode in ('depth', 'links') else bank.index_select(0, ids)


def fit(out, fold, seed, mode, obs, bank, links, labels, points, device):
    train, test = f.fold_ids(fold)
    torch.manual_seed(seed)
    model = Surface(mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    rng = np.random.default_rng(seed+fold)
    trace = []
    for _ in range(f.EPOCHS):
        steps = []
        for batch in np.array_split(rng.permutation(len(train)//3), 3):
            local = (batch[:, None]*3+np.arange(3)).ravel()
            global_ids = train[local]
            parents = global_ids[::3]//3
            f.check(np.array_equal(global_ids, (3*parents[:, None]+np.arange(3)).ravel()),
                    'whole-parent batch')
            ids = torch.as_tensor(global_ids, device=device)
            edges = tuple(x[ids] for x in links)
            group = tuple(x[local] for x in labels)
            opt.zero_grad(set_to_none=True)
            objective, parts = batch_loss(model, obs.subset(ids), selected(bank, ids, mode),
                                          edges, group, points, parents)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            steps.append(parts)
        trace.append(torch.stack(steps).mean(0).tolist())
    prefix = f'{mode}_{seed}_{fold}'
    with (out/(prefix+'.pt')).open('xb') as fp:
        torch.save(dict(state=model.state_dict(), seed=seed, mode=mode, fold=fold,
                        train=train.tolist(), test=test.tolist(), losses=trace), fp)
    ids = torch.as_tensor(test, device=device)
    pred = prequery(model, obs.subset(ids), selected(bank, ids, mode),
                    tuple(x[ids] for x in links))
    print(prefix, trace[-1], flush=True)
    return pred, trace


def reprocess(trained, files, obs, observed, arm, seed, device, policy):
    name = f'{arm}_{seed}'
    path = trained/f'blind_{name}.npz'
    f.check(f.sha(path) == files[path.name], 'blind readout')
    block, errors = {}, {}
    with np.load(path, allow_pickle=False) as source:
        all_rows = {k: source[k] for k in source.files}
    for fold in range(4):
        model, test = checkpoint(trained, dict(files=files), name, seed, arm, fold, device, Surface)
        frozen = {k: torch.as_tensor(x[test], device=device) for k, x in all_rows.items()}
        ids, reply = service(observed, test, device, policy)
        pred, err = predict(model, obs.subset(test), frozen, ids, reply)
        errors[f'{name}_{fold}'] = err
        for k, v in pred.items():
            if k not in block:
                block[k] = np.empty((39, *v.shape[1:]), np.float32)
            block[k][test] = v
    f.check(np.array_equal(block['risk'], all_rows['risk']), 'risk changed before purchase')
    return block, errors


def main(out, root, prep, capture, target, mapper, observed):
    device = setup()
    start = time.monotonic()
    meta = inputs(prep, capture)
    f.check(f.sha(target) == TARGET and f.sha(mapper/'done.json') == MAPPER and
            f.sha(observed/'done.json') == OBSERVATIONS, 'G9 input identity')
    seal = json.loads((mapper/'done.json').read_bytes())
    f.check(seal['capture'] == f.sha(capture/'done.json') and seal['public'] == PUBLIC, 'map input')
    with np.load(prep/'public.npz') as data:
        actions, valid = data['action'], data['valid']
        obs = view(data, device)
        addresses = geometry_addresses(data)
        baseline = static_prior(data['z'], valid, data['k'], actions).astype(np.float32)
        f.check(np.array_equal(obs.g.cpu().numpy(), baseline), 'F static prior')
        zeros = torch.zeros((39, f.N, 2, 3), device=device)
        f.check(torch.equal(warning(obs, zeros)[0], obs.g), 'zero-motion identity')
    bank = f.hidden(capture, meta['index'], device)
    trace, predictions, errors, files = {}, {}, {}, {}
    seen = np.zeros(39, int)
    for fold in range(4):
        train, test = f.fold_ids(fold)
        labels = training(observed, target, train, fold, device, addresses)
        points = {g: item.to(device) for g, item in
                  load_train_points(root, fold, actions, valid).items()}
        f.check(set(points) == set(train//3) and set(points).isdisjoint(test//3), 'point isolation')
        maps = {name: same_fold(mapper, seal, name, fold, device) for name in ('hy', 'geo')}
        for arm in ARMS:
            links = maps['geo' if arm == 'depth' else 'hy']
            for seed in f.SEEDS:
                pred, loss = fit(out, fold, seed, arm, obs, bank, links, labels, points, device)
                name = f'{arm}_{seed}'
                trace[f'{name}_{fold}'] = loss
                block = predictions.setdefault(name, {})
                for k, v in pred.items():
                    if k not in block:
                        block[k] = np.empty((39, *v.shape[1:]), np.float32)
                    block[k][test] = v
        seen[test] += 1
        del labels, points, maps, links
    f.check((seen == 1).all(), 'covered histories')
    del bank
    for name, table in predictions.items():
        f.write(out, 'blind_'+name, table, files)
    with (out/'training.json').open('x') as file:
        json.dump(trace, file, allow_nan=False)
    for path in [out/'training.json', *out.glob('*.pt')]:
        files[path.name] = f.sha(path)
    with (out/'prequery.json').open('x') as file:
        json.dump(dict(files=files, public=PUBLIC, target=TARGET, mapper=MAPPER),
                  file, sort_keys=True, indent=2, allow_nan=False)
    files['prequery.json'] = f.sha(out/'prequery.json')
    # No optimizer after this boundary. Responses cannot alter the acquired address set.
    print('sealed pre-query predictions', files['prequery.json'], flush=True)
    del predictions
    f.check(np.array_equal(addresses, read_service(observed)[0]), 'public query order')
    for arm in ARMS:
        tables = []
        for seed in f.SEEDS:
            pred, gaps = reprocess(out, files, obs, observed, arm, seed, device, 'geometry')
            errors.update(gaps)
            f.write(out, f'{arm}_{seed}', pred, files)
            tables.append(pred)
        avg = {k: np.mean([t[k] for t in tables], axis=0, dtype=float).astype(np.float32)
               for k in ('risk', *POSTS, 'common')}
        f.write(out, arm, avg, files)
    result = dict(modes=ARMS, seeds=f.SEEDS, epochs=f.EPOCHS, files=files, target=TARGET,
                  public=PUBLIC, capture=seal['capture'], service=OBSERVATIONS, mapper=MAPPER,
                  max_mass_error=max(errors.values()), mass_error=errors, peak=torch.cuda.max_memory_allocated(),
                  reserved=torch.cuda.max_memory_reserved(), seconds=time.monotonic()-start)
    with (out/'done.json').open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
