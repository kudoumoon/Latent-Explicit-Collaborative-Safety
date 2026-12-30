"""H1 paired signs. Reuse G9 input locks, exact architecture and trajectory batches."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68G_relations.surface_fit import (
    MAPPER, OBSERVATIONS, PUBLIC, TARGET, POSTS, Surface, checkpoint, f, geometry_addresses,
    inputs, load_train_points, merge_reply, predict, prequery, read_service, reply_loss,
    same_fold, selected, service, setup, static_prior, training, view, warning)
from .direction import prepare_direction, direction_loss

ARMS = ('surface', 'depth', 'links', 'broadcast', 'reverse')


def network(mode):
    f.check(mode in ARMS, 'H1 design')
    return Surface('surface' if mode == 'reverse' else mode)


def batch_loss(model, obs, h, edges, labels, points, parents, reverse):
    state, expected = model.encode(obs, h, edges)
    y, dense, ids, observed = labels
    prior = model.knots(obs, state, expected)
    raw, distance, anchor = warning(obs, prior)
    paid = merge_reply(expected, ids, observed, 'measured')
    after, _, _ = warning(obs, model.knots(obs, state, paid), anchor)
    signed = -distance if reverse else distance
    changes = [direction_loss(signed[3*j:3*j+3], points[int(g)]) for j, g in enumerate(parents)]
    single, double = torch.stack([torch.stack(pair) for pair in changes]).mean(0)
    before_bce = F.binary_cross_entropy_with_logits(raw, y)
    after_bce = F.binary_cross_entropy_with_logits(after, y)
    event = reply_loss(expected, dense)
    objective = .5*(before_bce+after_bce)+single+double+event
    return objective, torch.stack((before_bce, after_bce, single, double, event)).detach()


def fit(out, fold, seed, mode, obs, bank, links, labels, points, device):
    train, test = f.fold_ids(fold)
    torch.manual_seed(seed)
    model = network(mode).to(device)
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
                                          edges, group, points, parents, mode == 'reverse')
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
        model, test = checkpoint(trained, dict(files=files), name, seed, arm, fold, device, network)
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
            f.sha(observed/'done.json') == OBSERVATIONS, 'H1 input identity')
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
        points = {g: prepare_direction(item, fold, device) for g, item in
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
