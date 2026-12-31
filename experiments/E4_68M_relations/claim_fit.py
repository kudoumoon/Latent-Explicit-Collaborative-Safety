"""M15b. OUT DATA GROUP PREP TARGET OWNERS GRID PARENT IDENTITY LABELS CACHE BASE."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import first_claim as claim, quantile_draw as draw, ray_motion
from . import signature_fit as sf, wide, witness_pool as pool, witness_pool_fit as fit
from .train import f, setup, truth, seal, TARGET, OWNERS

BASE = '3753f3050f60469096e8d3f559da7468c639827725c78cd10bf5433e0afa2c3b'


def frozen_data(prep, data, group, cache, device):
    public, _, masks, _ = wide.read(data, group)
    with np.load(prep/'public.npz') as src:
        f.check(np.array_equal(src['action'], public['action'][:39]), 'action roster')
        bank = sf.tb.build(src, device)
        v = ray_motion.estimate(src)
        k = torch.as_tensor(src['k'], device=device, dtype=torch.float32)
        depth = torch.as_tensor(src['z'], device=device, dtype=torch.float32).flatten(2)
    normal = torch.as_tensor(v.normal, device=device, dtype=torch.float32)
    base = torch.as_tensor(v.motion['normal'], device=device, dtype=torch.float32)
    valid = torch.as_tensor(v.mask['normal'], device=device)
    hidden = claim.project_tokens(sf.core_taps.load(cache, device, producer='m68taps1'))
    return masks, bank, base, valid, normal, hidden, k, depth


@torch.no_grad()
def features(geom, bank, normal, motion, valid, q, hidden, k, depth, arm, te, frozen):
    source = torch.cat([geom(None,bank.batch(slice(i,i+6)))[0] for i in range(0,39,6)])
    gap = pool.diagonal(bank, normal, motion, q)
    sites = pool.represent(gap, source, valid)
    support = pool.controls(sites)['rank']
    f.check(np.array_equal(source[te].cpu().numpy(), frozen['source'][te])
            and np.array_equal(support[te].cpu().numpy(), frozen['support'][te]),
            'changed upstream prediction')
    return claim.examples(bank, motion, normal, q, gap, source, support, hidden, k, depth, arm)


@torch.no_grad()
def forecast(model, x, chosen, te, result):
    use = x[:, te]
    present = chosen[te] >= 0
    predictions = model(use, present).softmax(-1)
    empty = model(torch.zeros_like(use), torch.zeros_like(present)).softmax(-1)
    f.check(torch.isfinite(predictions).all() and torch.isfinite(empty).all(), 'probabilities')
    result['pick'][te] = chosen[te].cpu().numpy()
    for j, mode in enumerate(claim.MODES):
        result[mode+'_prob'][te] = predictions[j].cpu().numpy()
        result[mode+'_blank'][te] = empty[j].cpu().numpy()


def main(out, data, group, prep, target, owners, grid, parent, identity, labels, cache, base):
    dev = setup()
    for path, pin in ((grid, fit.GRID), (parent, draw.PARENT), (identity, sf.PARENT),
                      (labels, sf.LABELS), (cache, sf.CACHE), (base, BASE)):
        f.check(sf.curve.pinned(out, path) == pin, 'archive '+path.name)
    meta, old, lab, reference = [json.loads((d/'done.json').read_bytes())
                                 for d in (grid, identity, labels, base)]
    f.check(f.sha(prep/'public.npz') == fit.witness_score.PUBLIC
            and meta['parent'] == draw.PARENT and meta['k'] == 9
            and lab['site'] == sf.probe_edit.SITE and reference['grid'] == fit.GRID
            and reference['identity'] == sf.PARENT and reference['labels'] == sf.LABELS,
            'M14 bindings')
    masks, bank, motion, valid, normal, tokens, intrinsics, depth = frozen_data(
        prep, data, group, cache, dev)
    code = truth(target, owners)
    summary, files = {}, {}
    for seed in f.SEEDS:
        for arm in claim.ARMS:
            rank = f'{arm}_rank_{seed}.npz'
            f.check(f.sha(base/rank) == reference['files'][rank], 'M14b support')
            with np.load(base/rank) as z:
                frozen = {key: z[key] for key in ('fixed','source','support')}
            result = dict(fixed=frozen['fixed'], pick=np.full(code.shape, -2, np.int64))
            for mode in claim.MODES:
                for suffix in ('_prob', '_blank'):
                    result[mode+suffix] = np.full((*code.shape, 3), np.nan, np.float32)
            seen = np.zeros(len(code), int)
            with draw.check_npz(grid, meta, arm, seed) as grid_file:
                for k, mask in enumerate(masks):
                    tr, te = (np.flatnonzero(mask[a]) for a in ('core', 'test_core'))
                    q = fit.grid_rows(grid_file, k, tr, te, dev)
                    geom = sf.recover(identity, old, seed, k, 'geometry', tr, te, dev)
                    pick, x = features(geom, bank, normal, motion, valid, q, tokens,
                                       intrinsics, depth, arm, te, frozen)
                    local = sf.fold_labels(labels, lab, tr, k, dev)
                    with np.load(labels/f'train_{k}.npz') as archive:
                        member = torch.as_tensor(archive['active'], device=dev)
                    model, trace, counts = claim.learn(
                        x[:, tr], pick[tr], local, member, torch.as_tensor(code[tr],device=dev), seed)
                    forecast(model, x, pick, te, result)
                    tag = f'{arm}_{seed}_{k}'
                    sf.fit.nested.save(out, tag+'.pt', model, trace, tr, files,
                                       arm=arm, seed=seed, fold=k, test=te.tolist())
                    summary[tag] = dict(counts=counts, final=trace[-1])
                    print(tag, counts, flush=True)
                    seen[te] += 1
            f.check((seen == 1).all() and (result['pick'] >= -1).all()
                    and all(np.isfinite(x).all() for x in result.values()), 'complete F3')
            file = f'{arm}_{seed}.npz'
            with (out/file).open('xb') as stream:
                np.savez_compressed(stream, **result)
            files[file] = f.sha(out/file)
    seal(out, architecture='FirstClaim', arms=claim.ARMS, modes=claim.MODES, seeds=f.SEEDS,
         parent=draw.PARENT, grid=fit.GRID, base=BASE, labels=sf.LABELS, identity=sf.PARENT,
         files=files, summary=summary, steps=claim.STEPS, target=TARGET, owners=OWNERS,
         group=wide.GROUP, data=wide.DATA, cache=sf.CACHE, public=fit.witness_score.PUBLIC,
         peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
