"""M2. All F3 actions, supervised only within the original training parents."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations import learn as f
from experiments.E4_68G_relations.links import setup, inputs
from experiments.E4_68G_relations.frozen import common_inputs
from experiments.E4_68G_relations.mapped import same_fold
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68J_evidence.proof import OWNERS
from experiments.E4_68K_relations.ledger import FIELD
from experiments.E4_68L_evidence.dual import classify, TARGET
from .model import ARMS, SourceRelation, objective

MAP = 'af39ba4ce67f2c2ca7135578fba59344c7c251a99dfd0237958781840c28eca8'
EPOCHS = 10


def truth(target, owners):
    f.check(f.sha(target) == TARGET and f.sha(owners) == OWNERS, 'source editions')
    with np.load(target) as data, np.load(owners) as bounds:
        fixed, active, _ = classify(bounds, data)
    f.check(not ((fixed == 'REVIEW') | (active == 'REVIEW')).any(), 'unresolved source')
    return (fixed == 'BLOCK').astype(np.int64) + 2*(active == 'BLOCK')


def features(prep, field, mapper, device):
    f.check(f.sha(field/'done.json') == FIELD and f.sha(mapper/'done.json') == MAP, 'view pins')
    meta = json.loads((field/'done.json').read_bytes())
    maps = json.loads((mapper/'done.json').read_bytes())
    f.check(f.sha(field/'public.npz') == meta['files']['public.npz'], 'public geometry')
    common, actions = common_inputs(prep, device)
    with np.load(field/'public.npz') as view:
        f.check(np.array_equal(actions, view['action']), 'alignment')
        public = tuple(torch.as_tensor(view[k], device=device) for k in ('sphere', 'motion'))
    return (*common, *public), maps


def train(net, seed, k, x, bank, targets, code):
    train, test = f.fold_ids(k)
    device = x[0].device
    rows = torch.as_tensor(train, device=device)
    lab = (*f.supervision(targets, train, device), torch.as_tensor(code[train], device=device))
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    rng = np.random.default_rng(seed+k)
    curve = []
    for epoch in range(EPOCHS):
        parts = []
        for sub in np.array_split(rng.permutation(len(train)//3), 3):
            idx = torch.as_tensor((3*sub[:, None] + np.arange(3)).ravel(), device=device)
            ids = rows[idx]
            opt.zero_grad(set_to_none=True)
            pred = net(None if net.arm == 'geometry' else bank[ids], tuple(v[ids] for v in x))
            loss, stats = objective(pred, tuple(v[idx] for v in lab), net.arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            parts.append(stats)
            del pred, loss
        curve.append(torch.stack(parts).mean(0).tolist())
    f.check(np.isfinite(curve).all(), 'curve')
    return net.eval(), curve, train, test


@torch.no_grad()
def predict(net, x, bank, test):
    batches = []
    for sub in np.array_split(test, 3):
        ids = torch.as_tensor(sub, device=x[0].device)
        values = net(None if net.arm == 'geometry' else bank[ids], tuple(v[ids] for v in x))
        batches.append(dict(risk=values['risk'].sigmoid(), state=values['logp'].exp(),
                            site=values['site']))
    return {k: torch.cat([v[k] for v in batches]).cpu().numpy() for k in batches[0]}


def main(out, prep, cap, target, owners, field, mapper, arms):
    f.check(len(set(arms)) == len(arms) and set(arms) <= set(ARMS) and arms, 'arms')
    device = setup()
    info = inputs(prep, cap)
    common, maps = features(prep, field, mapper, device)
    code = truth(target, owners)
    bank = None if arms == ['geometry'] else f.hidden(cap, info['index'], device)
    files, curves = {}, {}
    for arm in arms:
        mapping = 'geo' if arm == 'geometry' else 'hy'
        for seed in f.SEEDS:
            seen = np.zeros(39, int)
            rows = {}
            for k in range(4):
                x = (*common, *same_fold(mapper, maps, mapping, k, device))
                torch.manual_seed(seed)
                net = SourceRelation(arm).to(device)
                net, history, tr, test = train(net, seed, k, x, bank, target, code)
                prefix = f'{arm}_{seed}_{k}'
                dst = out/(prefix+'.pt')
                with dst.open('xb') as fp:
                    torch.save(dict(state=net.state_dict(), arm=arm, seed=seed, fold=k,
                                    train=tr.tolist(), test=test.tolist()), fp)
                files[dst.name] = f.sha(dst)
                curves[prefix] = history
                seen[test] += 1
                for key, v in predict(net, x, bank, test).items():
                    if key not in rows:
                        rows[key] = np.empty((39, *v.shape[1:]), dtype=v.dtype)
                    rows[key][test] = v
                print(prefix, history[-1], flush=True)
                del net, x
            f.check((seen == 1).all(), 'held out history coverage')
            f.write(out, f'{arm}_{seed}', rows, files)
            del rows
    with (out/'training.json').open('x') as fp:
        json.dump(curves, fp, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out, files=files, arms=arms, public=info['public'], capture=f.sha(cap/'done.json'),
         field=FIELD, mapper=MAP, target=TARGET, owners=OWNERS, seeds=f.SEEDS, epochs=EPOCHS,
         peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:8]), sys.argv[8:])
