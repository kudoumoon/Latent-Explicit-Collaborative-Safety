"""M3. Nested event exposure, identical fold-specific core batches and step counts."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68F_relations import learn as f
from experiments.E4_68F_relations.model import mean_masked
from experiments.E4_68G_relations import align
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68L_evidence import nested
from . import partition
from .model import SourceRelation, objective
from .train import truth, TARGET, OWNERS
from .wide_inputs import FIELDS, public_geometry, verify_f3, motion_mask

DATA = '344195ac317ed5209e3b100030a339b5828d47a7de1e9019ee0c0f4f67910249'
GROUP = 'e4231e5c1e9172f13d7a9bc8e2f1b9fc41a1f12647f564170949dde0598a00ec'
DOSES = ('core', 'remote', 'all')
STEPS = 36


def read(data, group):
    f.check(f.sha(data/'done.json') == DATA and f.sha(group/'done.json') == GROUP, 'editions')
    meta = json.loads((data/'done.json').read_bytes())
    part = json.loads((group/'done.json').read_bytes())
    f.check(part['prepared'] == DATA and
            f.sha(group/'partition.npz') == part['files']['partition.npz'], 'partition')
    for name in ('public', 'targets'):
        f.check(f.sha(data/(name+'.npz')) == meta[name], 'edition '+name)
    with np.load(data/'public.npz') as p, np.load(data/'targets.npz') as t:
        view = {k: p[k] for k in FIELDS}
        groups = {k: t[k] for k in partition.COLUMNS}
        y = t['y'].astype(np.float32)
    fold, linked, masks = partition.design(groups)
    with np.load(group/'partition.npz') as ref:
        f.check(np.array_equal(ref['fold'], fold) and np.array_equal(ref['linked'], linked)
                and all(np.array_equal(ref[key][k], m) for k, row in enumerate(masks)
                        for key, m in row.items()), 'partition replay')
    ids = groups['group']
    f.check(np.array_equal(ids[:39], np.arange(39)//3) and np.unique(ids).size == 61
            and y.shape == (195, 34) and np.isin(y, [0, 1]).all(), 'sequence')
    for g in np.unique(ids):
        ix = ids == g
        f.check(ix.sum() in (3, 4) and all((arr[ix] == arr[ix][0]).all() for arr in (
            view['action'], view['pose'][:, -1], view['z'][:, -1], view['valid'][:, -1])),
            'incomparable views')
    return view, ids, masks, y


def schedule(groups, masks, seed, fold):
    """All auxiliary slots refer to complete events. Draws are independent of labels."""
    rng = np.random.default_rng([seed, fold, 6803])
    core = np.unique(groups[masks['core']])
    extra = rng.permutation(np.unique(groups[masks['all'] & ~masks['core']]))
    f.check(len(extra) == STEPS and len(core) >= 3, 'event counts')
    batches = []
    while len(batches) < STEPS:
        perm = rng.permutation(core)
        batches.extend(perm[i:i+3] for i in range(0, len(perm)-2, 3))
    replace = np.concatenate([rng.permutation(core) for _ in range(1+STEPS//len(core))])
    rows = {int(g): np.flatnonzero(groups == g) for g in np.unique(groups)}
    result = {dose: [] for dose in DOSES}
    for t, g in enumerate(extra):
        primary = np.concatenate([rows[i] for i in batches[t]])
        f.check(len(primary) == 9 and masks['core'][primary].all(), 'invalid core')
        for dose in DOSES:
            use = masks[dose][rows[g]]
            f.check(use.all() or not use.any(), 'split event')
            aux = rows[g if use.all() else replace[t]]
            f.check(masks[dose][aux].all() and len(aux) in (3, 4), 'invalid auxiliary event')
            result[dose].append((primary, aux))
    for dose in DOSES:
        seen = np.unique(np.concatenate([x for pair in result[dose] for x in pair]))
        f.check(np.array_equal(seen, np.flatnonzero(masks[dose])), 'dose coverage')
    return result


def auxiliary(r, y):
    """One event of any native branch count. Unknown owners never become negatives."""
    bce = F.binary_cross_entropy_with_logits(r, y)
    pairs = mean_masked(F.softplus(r[:, None]-r[:, :, None]), y[:, :, None] > y[:, None])
    gap = r[:, None]-r[None, :]
    diff = y[:, None]-y[None, :]
    stable = diff == 0
    ref = (gap * stable).sum(-1, keepdim=True)/stable.sum(-1, keepdim=True).clamp_min(1)
    change = mean_masked(F.softplus(-gap)+F.softplus(ref-gap), diff > 0)
    return bce + .25*pairs + .18*change, torch.stack((bce, pairs, change)).detach()


def hidden(bank, rows, device, prefix=None):
    if bank is None:
        return None
    if prefix is not None and np.max(rows) < 39:
        return prefix[torch.as_tensor(rows, device=device)]
    from .wide_bank import select
    return select(bank, rows, device)


def mappings(out, files, view, bank, link, masks, device):
    """Train a fresh mapper on core train only. Reuse within fold across all doses."""
    f.check(f.sha(link) == nested.LINK, 'mapper edition')
    with np.load(link) as src:
        answer = torch.as_tensor(src['labels'], device=device)
    z = torch.as_tensor(view['z'][:, align.TAPS], dtype=torch.float32, device=device).flatten(2)
    valid = torch.as_tensor(view['valid'][:, align.TAPS], device=device).flatten(2)
    addr, dx, dy = align.window(device)
    grid = addr.repeat(39*5, 1)
    empty = z.new_zeros((5, align.N, 3))
    models = []
    results = [[] for _ in masks]
    for start in range(0, 195, 39):
        x = z.new_empty((39, 5, align.N, align.K, align.DIM))
        ok = valid.new_empty(x.shape[:-1])
        for i in range(39):
            row = start+i
            h = empty if bank is None else hidden(bank, np.array([row]), device)[0]
            x[i], ok[i] = align.make_edges(h, z[row], valid[row], addr, dx, dy)
        x = x.view(-1, align.K, align.DIM)
        ok = ok.view(-1, align.K)
        for block in x.split(8192):
            f.check(torch.isfinite(block).all(), 'alignment features')
        del block, h
        if start == 0:
            for k, mask in enumerate(masks):
                core = np.flatnonzero(mask['core'])
                net, losses, null = align.fit(x, ok, answer, grid, core, bank is not None)
                f.check(np.isfinite(losses).all(), 'alignment losses')
                nested.save(out, f'link_{k}.pt', net, losses, core, files, null=null, seed=6804)
                models.append(net)
        for k, net in enumerate(models):
            results[k].append(align.predict(net, x, ok, grid))
        del x, ok
        print('mapped', start+39, flush=True)
    return [tuple(torch.cat(parts) for parts in zip(*v, strict=True)) for v in results]


def project(net, inputs, bank, prefix, sub):
    device = inputs[0].device
    idx = torch.as_tensor(sub, device=device)
    return net(hidden(bank, sub, device, prefix), tuple(t[idx] for t in inputs))


def fit(net, inputs, bank, prefix, primary, labels, y, plan):
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    curve = []
    for sub, extra in plan:
        # Positions in the sorted primary training subset, preserving triples.
        local = np.searchsorted(primary, sub)
        f.check(np.array_equal(primary[local], sub), 'primary alignment')
        idx = torch.as_tensor(local, device=inputs[0].device)
        opt.zero_grad(set_to_none=True)
        out = project(net, inputs, bank, prefix, sub)
        loss, stats = objective(out, tuple(x[idx] for x in labels), net.arm)
        (.75*loss).backward()
        del out, loss
        out = project(net, inputs, bank, prefix, extra)
        cost, aux = auxiliary(out['risk'], torch.as_tensor(y[extra], device=idx.device))
        (.25*cost).backward()
        del cost, out
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        curve.append(torch.cat((stats, aux, norm[None])).tolist())
    f.check(np.isfinite(curve).all(), 'training')
    return net.eval(), curve


@torch.no_grad()
def fill(net, inputs, bank, prefix, test, rows):
    for start in range(0, len(test), 6):
        sub = test[start:start+6]
        v = project(net, inputs, bank, prefix, sub)
        rows['risk'][sub] = v['risk'].sigmoid().cpu().numpy()
        rows['state'][sub] = v['logp'].exp().cpu().numpy()
        small = sub < 39
        if small.any():
            rows['site'][sub[small]] = v['site'][:small.sum()].cpu().numpy()


def main(out, data, group, target, owners, link, arm, captures):
    f.check((arm == 'geometry' and not captures) or (arm == 'bound' and len(captures) == 6),
            'exclusive arm')
    device = align.setup()
    view, groups, masks, y = read(data, group)
    code = truth(target, owners)
    f.check(np.array_equal(code != 0, y[:39]), 'source union agreement')
    common = public_geometry(view, device)
    verify_f3(view, common)
    print('F3 geometry verified', flush=True)
    files = {}
    f.write(out, 'motion', dict(usable=motion_mask(view)), files)
    bank = None
    if captures:
        from .wide_bank import load_bank
        bank = load_bank(data, captures[0], captures[1], captures[2:])
    maps = mappings(out, files, view, bank, link, masks, device)
    torch.cuda.empty_cache()
    prefix = hidden(bank, np.arange(39), device)
    plans, curves = {}, {}
    for k, pair in enumerate(maps):
        f.write(out, f'map_{k}', dict(index=pair[0].cpu().numpy(),
                                    weight=pair[1].cpu().numpy()), files)
    for seed in f.SEEDS:
        trials = [schedule(groups, mask, seed, k) for k, mask in enumerate(masks)]
        for dose in DOSES:
            rows = dict(risk=np.full((195, 34), np.nan, np.float32),
                        state=np.full((195, 34, 4), np.nan, np.float32),
                        site=np.full((39, 34, 7800), np.nan, np.float32))
            seen = np.zeros(195, int)
            for k, (mask, pair) in enumerate(zip(masks, maps, strict=True)):
                tr = np.flatnonzero(mask[dose])
                core, test = np.flatnonzero(mask['core']), np.flatnonzero(~mask['all'])
                lab = (*f.supervision(target, core, device), torch.as_tensor(code[core], device=device))
                inputs = (*common, *pair)
                plan = trials[k][dose]
                torch.manual_seed(seed)
                model = SourceRelation(arm).to(device)
                model, trace = fit(model, inputs, bank, prefix, core, lab, y, plan)
                tag = f'{dose}_{seed}_{k}'
                plans[tag] = [[u.tolist(), v.tolist()] for u, v in plan]
                curves[tag] = trace
                nested.save(out, tag+'.pt', model, trace, tr, files, seed=seed, arm=arm,
                            fold=k, test=test.tolist())
                fill(model, inputs, bank, prefix, test, rows)
                seen[test] += 1
                print(tag, trace[-1], flush=True)
                del model, lab
            f.check((seen == 1).all(), 'OOF rows')
            f.write(out, f'{dose}_{seed}', rows, files)
    for name, values in [('plans', plans), ('training', curves)]:
        with (out/(name+'.json')).open('x') as fp:
            json.dump(values, fp, allow_nan=False)
        files[name+'.json'] = f.sha(out/(name+'.json'))
    seal(out, files=files, group=GROUP, dataset=DATA, target=TARGET, owners=OWNERS,
         link=nested.LINK, captures=[f.sha(x/'done.json') for x in captures], arm=arm,
         doses=DOSES, seeds=f.SEEDS, steps=STEPS, peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:7]), sys.argv[7], list(map(Path, sys.argv[8:])))
