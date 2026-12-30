"""M7b. Predict the past of a material centre before reading any actions.

OUT DATA GROUP PREP CAP TARGET OWNERS FIELD GEO REFERENCE CLOCK CACHE
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68G_relations.surface import view
from . import core_taps, curve_fit as curve, curve_score, wide, witness_fit as fit
from .material_model import Material, ARMS, terms, clearance, concern, RADIUS
from .train import f, truth, setup, inputs, seal, TARGET, OWNERS, FIELD
from .witness import readout

CLOCK = '22dc0feef9d6538a827186aeaa16c2253d520b47f7477882640a7eb5d0fa4041'


def supervision(clock, measured, tr):
    """No oracle action or future trajectory is opened by this loader."""
    meta = json.loads((clock/'done.json').read_bytes())
    path = clock/'material.npz'
    f.check(meta['files'][path.name] == f.sha(path), 'material labels')
    with np.load(path, allow_pickle=False) as labels:
        f.check(set(labels.files) == {'mask','past'}, 'label isolation')
        mask = torch.as_tensor(labels['mask'][tr], device=measured.xyz.device)
        past = torch.as_tensor(labels['past'][tr], device=measured.xyz.device, dtype=measured.xyz.dtype)
    valid = measured.valid[tr, -1]
    f.check(mask.dtype == torch.bool and valid.shape == mask.shape
            and not (mask & ~valid).any() and torch.isfinite(past).all()
            and past.shape == (len(tr), 3, mask.shape[1], 3), 'teacher')
    move = past-measured.xyz[tr, None, -1]
    return valid, mask, move


def forward(model, x, bank, ids):
    ix = torch.as_tensor(ids, device=bank.device)
    return model(None if model.arm == 'geometry' else bank[ix], fit.batch(x, ix))


def train(model, x, bank, tr, targets, plan):
    trace = []
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    for ids, _ in plan:
        loc = np.searchsorted(tr, ids)
        f.check(np.array_equal(tr[loc], ids) and np.array_equal(
            ids, (ids[::3, None]+np.arange(3)).ravel()) and not (ids[::3]%3).any(), 'aligned triples')
        values = forward(model, x, bank, ids)
        loss = terms(*values, *(y[loc] for y in targets))
        fit.update(model, opt, loss.sum())
        trace.append(loss.detach().tolist())
        del values, loss
    f.check(np.isfinite(trace).all(), 'training trace')
    return model.eval(), trace


@torch.no_grad()
def predict(model, x, bank, ids, measured):
    chunks = []
    for start in range(0, len(ids), 6):
        sub = ids[start:start+6]
        frame = measured.subset(sub)
        source, motion = forward(model, x, bank, sub)
        row = dict(source=source, motion=motion)
        for key in (('moving', 'static') if model.arm == 'material' else ('moving',)):
            disp = motion if key == 'moving' else torch.zeros_like(motion)
            distance = clearance(frame.xyz[:, -1], disp, frame.plane, frame.actions)
            row[key] = concern(source, distance, frame.valid[:, -1])
        chunks.append({k: v.cpu() for k,v in row.items()})
    return {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}


def scores(row, key):
    # Curve calibration expects -x/radius. Here x is only a scaled log score.
    # It is never measured or reported as a metric clearance.
    return row[key].amax(-1)


def infer(train_pred, test_pred, key, labels, fixed):
    law = curve.calibrate(-RADIUS*scores(train_pred, key), labels)
    prob = readout(scores(test_pred, key)[..., None], fixed, law)
    motion = test_pred['motion']
    if key == 'static':
        motion = torch.zeros_like(motion)
    return law, dict(**prob, source=test_pred['source'], motion=motion,
                     support=test_pred[key], fixed=fixed)


def main(out, data, group, prep, cap, target, owners, field, geo, reference, clock, cache):
    device = setup()
    key = curve.pinned(out, reference)
    receipt = json.loads((reference/'done.json').read_bytes())
    f.check(key == curve_score.FIXED_FROM and curve.pinned(out, clock) == CLOCK, 'fixed or clock')
    cache_sha = curve.pinned(out, cache)
    info = inputs(prep, cap)
    common, graphs, groups, masks, _ = fit.prepare(data, group, prep, field, geo, device)
    code = truth(target, owners)
    with np.load(prep/'public.npz') as src:
        measured = view(src, device)
    targets = [supervision(clock, measured, np.flatnonzero(mask['core'])) for mask in masks]
    bank = core_taps.load(cache, device)
    print('loaded native slots', tuple(bank.shape), flush=True)
    files, curves = {}, {}
    for seed in f.SEEDS:
        fixed = curve.anchor(reference, receipt, seed)
        for arm in ARMS[:-1]:
            seen = np.zeros(39, int)
            records = {}
            for k, mask in enumerate(masks):
                tr, te = (np.flatnonzero(mask[q]) for q in ('core', 'test_core'))
                plan = wide.schedule(groups, mask, seed, k)['core']
                x = (common[0], *graphs[k])
                torch.manual_seed(seed)
                model, trace = train(Material(arm).to(device), x, bank, tr, targets[k], plan)
                train_pred = predict(model, x, bank, tr, measured)
                test_pred = predict(model, x, bank, te, measured)
                laws = {}
                for name in ((arm, 'static') if arm == 'material' else (arm,)):
                    mode = 'static' if name == 'static' else 'moving'
                    law, result = infer(train_pred, test_pred, mode, code[tr], fixed[te])
                    laws[name] = law
                    dst = records.setdefault(name, {})
                    for field_name, value in result.items():
                        f.check(value.dtype == torch.float32 and torch.isfinite(value).all(),
                                'non-native or invalid prediction')
                        if field_name not in dst:
                            dst[field_name] = np.full((39, *value.shape[1:]), np.nan, np.float32)
                        dst[field_name][te] = value.numpy()
                tag = f'{arm}_{seed}_{k}'
                fit.nested.save(out, tag+'.pt', model, trace, tr, files, arm=arm, seed=seed,
                                fold=k, test=te.tolist(), readout=laws)
                curves[tag] = dict(train=trace, rates={n:v['weight'].tolist() for n,v in laws.items()})
                seen[te] += 1
                del model, train_pred, test_pred
                print(tag, trace[-1], flush=True)
            f.check((seen == 1).all(), 'OOF roster')
            for name, values in records.items():
                f.write(out, f'{name}_{seed}', values, files)
    with (out/'training.json').open('x') as stream:
        json.dump(curves, stream, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out, architecture='Material', files=files, public=info['public'], group=wide.GROUP,
         dataset=wide.DATA, owners=OWNERS, target=TARGET, arms=ARMS, seeds=f.SEEDS,
         steps=wide.STEPS, fixed_from=key, capture=f.sha(cap/'done.json'), field=FIELD, geo=fit.GEO,
         cache=cache_sha, clock=CLOCK, peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
