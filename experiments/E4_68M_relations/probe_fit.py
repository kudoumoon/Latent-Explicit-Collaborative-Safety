"""M10. Freeze each M9 model and learn only a shared history-to-motion correction.

python -B -m experiments.E4_68M_relations.probe_fit OUT DATA GROUP PREP CAP TARGET OWNERS FIELD GEO REFERENCE CLOCK CACHE EFFECT

Pin REFERENCE, CLOCK, CACHE and EFFECT receipts in OUT/dependencies. Only done.json is public.
"""
import json
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68G_relations.surface import view
from . import core_taps, curve_fit as curve, curve_score, effect_fit as effect
from . import material_fit as mat, material_model as mm, wide, witness_fit as fit
from .train import f, truth, setup, inputs, seal, TARGET, OWNERS, FIELD
from .witness import readout
from .witness_edit import checkpoint

EFFECT = '2095ee8b25669b33c619715e3bb72af9fa824df4e169b1ecbe320421d8b4a9c2'
ARMS = ('rank', 'endpoint', 'teacher', 'geometry', 'misplaced', 'broadcast')
TRACE = ('loss', 'pairs', 'grad_norm', 'delta_rms_m')


class Frozen(NamedTuple):
    hidden: torch.Tensor
    source: torch.Tensor
    motion: torch.Tensor

    def subset(self, rows):
        return Frozen(*(x[rows] for x in self))


class Probe(nn.Linear):
    """One correction per centre in units of the capsule radius, shared by all actions."""
    def __init__(self):
        super().__init__(32, 9)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, hidden):
        return super().forward(hidden).unflatten(-1, (3, 3)).transpose(1, 2)*mm.RADIUS


def restore(folder, receipt, base, seed, fold, tr, te, device):
    name = f'{base}_{seed}_{fold}'
    state = checkpoint(folder, receipt, name, tr, te)
    arm = 'material' if base == 'effect' else base
    f.check((state['arm'], state['seed'], state['fold'], state['net_arm']) ==
            (base, seed, fold, arm) and len(state['losses']) == wide.STEPS, 'M9 checkpoint')
    net = mm.Material(arm)
    net.load_state_dict(state['state'], strict=True)
    return net.requires_grad_(False).eval().to(device), state['readout'][base]


@torch.no_grad()
def encode(net, x, bank, ids):
    """Capture the input of M9's final linear map using the original prediction batches."""
    hidden, source, motion = [], [], []
    with net.field[-1].register_forward_pre_hook(lambda layer, args: hidden.append(args[0])):
        for i in range(0, len(ids), 6):
            s, d = mat.forward(net, x, bank, ids[i:i+6])
            source.append(s)
            motion.append(d)
    frozen = Frozen(torch.cat(hidden), torch.cat(source), torch.cat(motion))
    f.check(frozen.hidden.shape == (*frozen.source.shape, 32) and
            all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in frozen),
            'M9 frozen fields')
    return frozen


def flips(code):
    """Positive-to-negative activity pairs at identical actions within each training event."""
    c = code.unflatten(0, (-1, 3))
    fixed = c % 2
    f.check(((0 <= c) & (c <= 3)).all() and (fixed == fixed[:, :1]).all(),
            'training source states')
    active = c >= 2
    mask = active[:, :, None] & ~active[:, None]
    f.check(mask.flatten(1).any(1).all(), 'event without activity flips')
    return mask, fixed


def paired_loss(score, code, original, endpoint):
    """Keep endpoint multiplicities, with equal pair weights within equally weighted events."""
    mask, fixed = flips(code)
    s = score.unflatten(0, (-1, 3))
    f.check(s.shape == fixed.shape, 'training actions')
    if endpoint:
        z = s*original['weight'].to(s)[:, 0][fixed] + original['bias'].to(s)[fixed]
        values = .5*(F.softplus(-z[:, :, None]) + F.softplus(z[:, None]))
    else:
        values = F.softplus(s[:, None] - s[:, :, None])
    counts = mask.sum((1, 2, 3))
    return ((values*mask).sum((1, 2, 3))/counts).mean(), counts.sum()


def training_order(log_support, code):
    mask, fixed = flips(code)
    score = log_support.amax(-1).unflatten(0, (-1, 3))
    diff = score[:, :, None] - score[:, None]
    counts = {}
    for bit, key in enumerate(('swap', 'release')):
        pairs = mask & (fixed[:, :, None] == bit)
        counts[key] = dict(n=int(pairs.sum()), wins=int((diff[pairs] > 0).sum()),
                           ties=int((diff[pairs] == 0).sum()))
    return counts


def support(frame, source, motion):
    gap = effect.moving_gap(frame.xyz[:, -1], motion, frame.plane, frame.actions)
    return mm.concern(source, gap, frame.valid[:, -1])


def local_rows(tr, ids):
    loc = np.searchsorted(tr, ids)
    f.check(len(ids) % 3 == 0 and not (ids[::3] % 3).any()
            and np.array_equal(ids, (ids[::3, None]+np.arange(3)).ravel())
            and (loc < len(tr)).all() and np.array_equal(tr[loc], ids),
            'complete training triples')
    return loc


def train(arm, frozen, frame, tr, labels, original, plan, target=None):
    """All arrays are restricted to this checkpoint's training partition before entry."""
    f.check(arm in ARMS and (arm == 'teacher') == (target is not None), 'probe supervision')
    head = Probe().to(frozen.hidden.device)
    opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for ids, _ in plan:
        loc = local_rows(tr, ids)
        batch = frozen.subset(loc)
        delta = head(batch.hidden)
        log_q = support(frame.subset(loc), batch.source, batch.motion + delta)
        if arm == 'teacher':
            # M9 identity loss is constant because the entire identity branch is frozen.
            loss = sum(effect.objectives(log_q.exp(), target[loc], 'effect'))
            count = 0
        else:
            loss, count = paired_loss(log_q.amax(-1), labels[loc], original, arm == 'endpoint')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        trace.append([float(loss.detach()), int(count), float(norm),
                      float(delta.detach().square().mean().sqrt())])
    f.check(np.isfinite(trace).all(), 'probe trace')
    return head.eval(), trace


@torch.no_grad()
def predict(head, frozen, frame):
    motion = frozen.motion + head(frozen.hidden)
    moving = support(frame, frozen.source, motion)
    return dict(source=frozen.source.cpu(), motion=motion.cpu(), moving=moving.cpu())


def evaluate(head, train_fields, test_fields, train_frame, test_frame, labels, fixed, original):
    tr = predict(head, train_fields, train_frame)
    te = predict(head, test_fields, test_frame)
    law, values = mat.infer(tr, te, 'moving', labels, fixed)
    values['fixed_law_risk'] = readout(mat.scores(te, 'moving')[..., None], fixed, original)['risk']
    static = support(test_frame, test_fields.source, torch.zeros_like(test_fields.motion))
    values['static_risk'] = readout(static.amax(-1).cpu()[..., None], fixed, law)['risk']
    return law, values, training_order(tr['moving'], torch.as_tensor(labels))


def main(out, data, group, prep, cap, target, owners, field, geo, reference, clock, cache, model):
    device = setup()
    key = curve.pinned(out, reference)
    f.check(key == curve_score.FIXED_FROM and curve.pinned(out, clock) == mat.CLOCK
            and curve.pinned(out, cache) == effect.CACHE and curve.pinned(out, model) == EFFECT,
            'M10 editions')
    receipt = json.loads((reference/'done.json').read_bytes())
    parent = json.loads((model/'done.json').read_bytes())
    info = inputs(prep, cap)
    common = dict(public=info['public'], group=wide.GROUP, dataset=wide.DATA, owners=OWNERS,
                  target=TARGET, seeds=list(f.SEEDS), steps=wide.STEPS, fixed_from=key,
                  capture=f.sha(cap/'done.json'), field=FIELD, geo=fit.GEO,
                  cache=effect.CACHE, clock=mat.CLOCK)
    f.check(parent['architecture'] == 'Effect' and parent['arms'] == list(effect.ARMS)
            and all(parent[k] == v for k, v in common.items()), 'M9 provenance')
    public, graphs, groups, masks, _ = fit.prepare(data, group, prep, field, geo, device)
    code = truth(target, owners)
    with np.load(prep/'public.npz') as src:
        measured = view(src, device)
    bank = core_taps.load(cache, device, producer='m68taps1')
    files, curves = {}, {}
    for seed in f.SEEDS:
        fixed = curve.anchor(reference, receipt, seed)
        records = {a: {} for a in ARMS}
        seen = np.zeros(39, int)
        for k, mask in enumerate(masks):
            tr, te = (np.flatnonzero(mask[q]) for q in ('core', 'test_core'))
            f.check(np.array_equal(np.sort(np.r_[tr, te]), np.arange(39))
                    and not np.intersect1d(tr//3, te//3).size, 'F3 split')
            x = (public[0], *graphs[k])
            plan = wide.schedule(groups, mask, seed, k)['core']
            f.check(len(plan) == wide.STEPS, 'probe steps')
            train_frame, test_frame = measured.subset(tr), measured.subset(te)
            labels = torch.as_tensor(code[tr], device=device)
            for base, arms in (('effect', ARMS[:3]), *((a, (a,)) for a in ARMS[3:])):
                net, original = restore(model, parent, base, seed, k, tr, te, device)
                training = encode(net, x, bank, tr)
                testing = encode(net, x, bank, te)
                before = training_order(support(train_frame, training.source, training.motion), labels)
                for arm in arms:
                    teacher = None
                    if arm == 'teacher':
                        teacher = effect.reference(train_frame, *mat.supervision(clock, measured, tr))
                    torch.manual_seed(seed)
                    head, trace = train(arm, training, train_frame, tr, labels, original, plan, teacher)
                    law, values, after = evaluate(head, training, testing, train_frame, test_frame,
                                                  code[tr], fixed[te], original)
                    effect.record(records[arm], values, te)
                    tag = f'{arm}_{seed}_{k}'
                    source = f'{base}_{seed}_{k}.pt'
                    fit.nested.save(out, tag+'.pt', head, trace, tr, files, arm=arm, seed=seed,
                                    fold=k, test=te.tolist(), readout={arm: law}, base=source,
                                    base_sha=parent['files'][source])
                    curves[tag] = dict(train=trace, rates=law['weight'].tolist(),
                                       before=before, after=after)
                    print(tag, trace[-1], before, after, flush=True)
            seen[te] += 1
        f.check((seen == 1).all(), 'OOF coverage')
        for arm, values in records.items():
            f.write(out, f'{arm}_{seed}', values, files)
    with (out/'training.json').open('x') as stream:
        json.dump(curves, stream, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out, architecture='Probe', files=files, **common, arms=ARMS, effect=EFFECT,
         trace_fields=TRACE, parameters=297, peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
