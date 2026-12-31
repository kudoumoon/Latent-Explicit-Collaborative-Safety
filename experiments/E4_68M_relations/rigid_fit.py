"""M16a. OUT DATA GROUP PREP TARGET OWNERS IDENTITY LABELS CACHE CLOCK."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import material_fit, rigid_field as rf, signature_fit as sf, wide, witness_score
from .train import f, setup, truth, seal, TARGET, OWNERS


def prepare(out, data, group, prep, identity, labels, cache, clock, dev):
    for path, pin in [(identity, sf.PARENT), (cache, sf.CACHE), (labels, sf.LABELS),
                      (clock, material_fit.CLOCK)]:
        f.check(sf.curve.pinned(out, path) == pin, 'dependency edition')
    parent, lab, hist = [json.loads((p/'done.json').read_bytes()) for p in
                         (identity, labels, clock)]
    f.check(f.sha(prep/'public.npz') == parent['public'] == hist['public'] ==
            lab['public'] == witness_score.PUBLIC and parent['cache'] == sf.CACHE
            and lab['site'] == sf.probe_edit.SITE
            and f.sha(clock/'material.npz') == hist['files']['material.npz'], 'alignment')
    public, groups, masks, _ = wide.read(data, group)
    with np.load(prep/'public.npz') as src:
        f.check(np.array_equal(src['action'], public['action'][:39]), 'action order')
        bank = sf.tb.build(src, dev)
        obs = rf.observations(src, sf.core_taps.load(cache, dev, producer='m68taps1'), bank)
    return parent, lab, groups, masks, bank, obs


def supervision(clock, labels, lab, bank, tr, k):
    filename = f'train_{k}.npz'
    f.check(f.sha(labels/filename) == lab['files'][filename], 'membership labels')
    with np.load(clock/'material.npz') as z, np.load(labels/filename) as m:
        f.check(set(z.files) == {'mask', 'past'} and np.array_equal(m['rows'], tr)
                and np.array_equal(m['active'], z['mask'][tr]), 'training membership')
        mask = torch.as_tensor(m['active'], device=bank.xyz.device)
        offset = torch.as_tensor(z['past'][tr], device=bank.xyz.device, dtype=bank.xyz.dtype)
    f.check(mask.dtype == torch.bool and not (mask & ~bank.valid[tr]).any()
            and torch.isfinite(offset).all(), 'observed training set')
    return mask, offset-bank.xyz[tr, None]


@torch.no_grad()
def source_prior(bank, parent, meta, tr, te, seed, k, dev):
    net = sf.recover(parent, meta, seed, k, 'geometry', tr, te, dev)
    result = torch.cat([net(None, bank.batch(slice(i, i+6)))[0] for i in range(0, 39, 6)])
    f.check(torch.isfinite(result).all(), 'source score')
    return result


def learn(arm, seed, obs, source, xyz, tr, lab, plan):
    torch.manual_seed(seed)
    net = rf.RigidField(arm).to(xyz.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for rows, _ in plan:
        indices = np.searchsorted(tr, rows)
        f.check(np.array_equal(tr[indices], rows), 'training histories')
        value = net(obs, source, xyz, rows)
        parts = rf.terms(value, lab[0][indices], lab[1][indices])
        sf.fit.update(net, opt, parts.sum())
        trace.append(parts.detach())
        del parts, value
    trace = torch.stack(trace)
    f.check(len(trace) == wide.STEPS and torch.isfinite(trace).all()
            and all(torch.isfinite(v).all() for v in net.parameters()), 'fitted motions')
    return net.requires_grad_(False).eval(), trace.cpu().tolist()


@torch.no_grad()
def predict(model, obs, source, bank):
    def batch(ids):
        b = bank.batch(ids)
        value = model(obs, source, bank.xyz, ids)
        result = {key: getattr(value, key).cpu() for key in
                  ('rotation', 'past', 'effective', 'spectrum', 'residual', 'available')}
        for key, d in zip(rf.MODES, (value.inverse, value.point, value.mean), strict=True):
            valid = b.valid if key != 'point' else b.valid & value.available.all(1)
            result[key+'_motion'] = d.cpu()
            result[key+'_support'] = rf.support(b, source[ids], d, valid).cpu()
        result['source'] = source[ids].cpu()
        return result
    rows = [batch(np.arange(i, min(i+6, len(source)))) for i in range(0, len(source), 6)]
    return {key: torch.cat([r[key] for r in rows]) for key in rows[0]}


def collect(row, output, tr, te, code):
    laws = {}
    for key in rf.MODES:
        peak = row[key+'_support'].amax(-1)
        law = sf.curve.calibrate(-rf.mm.RADIUS*peak[tr], code[tr])
        w, b = law['weight'][0, 0], law['bias'][0]
        row[key+'_weight'] = w.expand(len(code))
        row[key+'_bias'] = b.expand(len(code))
        row[key+'_activity'] = (peak.double()*w+b).sigmoid().float()
        laws[key] = law
    for key, v in row.items():
        if key not in output:
            output[key] = np.empty_like(v.numpy())
        output[key][te] = v.numpy()[te]
    return laws


def main(out, data, group, prep, target, owners, identity, labels, cache, clock):
    dev = setup()
    parent, lab, groups, masks, bank, obs = prepare(
        out, data, group, prep, identity, labels, cache, clock, dev)
    torch.cuda.empty_cache()
    code = truth(target, owners)
    files, summary = {}, {}
    for seed in f.SEEDS:
        saved = {arm: {} for arm in rf.ARMS}
        seen = np.zeros(39, dtype=int)
        for k, mask in enumerate(masks):
            tr, te = (np.flatnonzero(mask[key]) for key in ('core', 'test_core'))
            f.check(np.array_equal(np.sort(np.r_[tr, te]), np.arange(39)), 'fold split')
            prior = source_prior(bank, identity, parent, tr, te, seed, k, dev)
            train = supervision(clock, labels, lab, bank, tr, k)
            plan = wide.schedule(groups, mask, seed, k)['core']
            for arm in rf.ARMS:
                model, trace = learn(arm, seed, obs, prior, bank.xyz, tr, train, plan)
                row = predict(model, obs, prior, bank)
                laws = collect(row, saved[arm], tr, te, code)
                tag = f'{arm}_{seed}_{k}'
                sf.fit.nested.save(out, tag+'.pt', model, trace, tr, files, arm=arm, seed=seed,
                                   fold=k, test=te.tolist(), laws=laws)
                spec = row['spectrum'][te]
                summary[tag] = dict(start=trace[0], end=trace[-1],
                                    min_effective=float(row['effective'][te].min()),
                                    min_s2_ratio=float((spec[..., 1]/spec[..., 0]).min()),
                                    mean_rms=float(row['residual'][te].sqrt().mean()))
                print(tag, summary[tag], flush=True)
                del row, model
            seen[te] += 1
        f.check((seen == 1).all(), 'F3 OOF coverage')
        for arm, row in saved.items():
            f.check(all(np.isfinite(v).all() for v in row.values()), 'incomplete OOF')
            name = f'{arm}_{seed}.npz'
            with (out/name).open('xb') as fp:
                np.savez_compressed(fp, **row)
            files[name] = f.sha(out/name)
    seal(out, architecture='RigidField', modes=rf.MODES, arms=rf.ARMS, seeds=f.SEEDS,
         labels=sf.LABELS, clock=material_fit.CLOCK, identity=sf.PARENT, cache=sf.CACHE,
         group=wide.GROUP, data=wide.DATA, public=witness_score.PUBLIC, target=TARGET,
         owners=OWNERS, steps=wide.STEPS, summary=summary, files=files,
         peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
