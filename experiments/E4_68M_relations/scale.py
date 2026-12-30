"""M1. Single training fold complement to the frozen two- and three-fold banks."""
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.E4_68L_evidence import nested
from experiments.E4_68G_relations import align
from experiments.E4_68F_relations import learn as f


def fold_train(fold):
    f.check(fold in range(4), 'fold')
    return f.fold_ids(fold)[1]


def main(out, prep, cap, target, truth, reply, field):
    device = nested.setup()
    info = nested.inputs(prep, cap)
    f.check(f.sha(target) == nested.e.TARGET and f.sha(truth) == nested.LINK
            and f.sha(reply) == nested.REPLIES and f.sha(field/'done.json') == nested.FIELD, 'pins')
    with np.load(truth) as data:
        answer = torch.as_tensor(data['labels'], device=device)
    bank = f.hidden(cap, info['index'], device)
    common, _ = nested.common_inputs(prep, device)
    with np.load(prep/'public.npz') as data:
        z, valid = f.arrays(data, device)[:2]
    addr, dx, dy = align.window(device)
    parts = [align.make_edges(h, d, m, addr, dx, dy) for h, d, m in zip(
        bank, z[:, align.TAPS].flatten(2), valid[:, align.TAPS].flatten(2), strict=True)]
    edges = torch.cat([x for x, _ in parts]).view(-1, align.K, align.DIM)
    ok = torch.cat([m for _, m in parts]).view(-1, align.K)
    del parts
    addr = addr.repeat(39*5, 1)
    f.check(torch.isfinite(edges).all(), 'edges')
    files = {}
    for k in range(4):
        train = fold_train(k)
        model, losses, null = align.fit(edges, ok, answer, addr, train, True)
        f.check(np.isfinite(losses).all(), 'alignment')
        transport = align.predict(model, edges, ok, addr)
        nested.save(out, f'link_{k}.pt', model, losses, train, files, null=null, seed=6804)
        test = f.fold_ids(k)[0]
        for seed in f.SEEDS:
            net, curve = nested.refit(train, (*common, *transport), bank, target, reply, seed, 10+k)
            nested.save(out, f'g4_{k}_{seed}.pt', net, curve, train, files, seed=seed)
            risk, address = [], []
            with torch.no_grad():
                for sub in np.array_split(test, 5):
                    rows = torch.as_tensor(sub, device=device)
                    r, site = net(bank[rows], tuple(v[rows] for v in (*common, *transport)))[:2]
                    f.check(torch.isfinite(r).all() and torch.isfinite(site).all(), 'scores')
                    risk.append(r.sigmoid().cpu().numpy())
                    address.append(site.flatten(2).cpu().numpy())
            f.write(out, f'predict_{k}_{seed}', dict(test=test, risk=np.concatenate(risk),
                                                     site=np.concatenate(address)), files)
            print('one fold', k, seed, train.tolist(), curve[-1], flush=True)
    nested.e.seal(out, files=files, target=nested.e.TARGET, link=nested.LINK,
                  replies=nested.REPLIES, public=info['public'], capture=f.sha(cap/'done.json'),
                  seeds=f.SEEDS, epochs=f.EPOCHS, peak=torch.cuda.max_memory_allocated(),
                  reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
