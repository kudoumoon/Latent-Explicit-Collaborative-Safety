"""M15a. Privileged F3 CPU audit. OUT MODEL SITE TARGET PREP CLOCK PARENT GRID SCORE.

Use the M14b score inputs followed by the sealed M14a grid and M14b score
directories. Physical source and past positions are strictly offline oracles.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import material_model, motion_split, quantile_draw as draw, quantile_score as qs
from . import ray_motion, witness_edit, witness_pool_fit as fit, witness_pool_score as ws
from .curve_fit import pinned

MODEL = '3753f3050f60469096e8d3f559da7468c639827725c78cd10bf5433e0afa2c3b'
SCORE = '5590a1b6b4e53f7af7483247b3e36184daa6769715c8148dc5307079eaeb182b'
ARMS = ('geometry', 'hy', 'shifted')
MODES = ('rank', 'truth42')
PAIRED = (*ws.PAIRED, 'original_miss', 'original_false_free', 'original_swap_both',
          'fixed_miss', 'dual_miss', 'active_only_alarm', 'swap_win')


def replace42(v, active, past):
    """M13b projection. Preserve both other clocks and every unverified location."""
    base = v.motion['normal']
    check(ray_motion.TIMES == (24, 36, 42) and past.shape == base.shape
          and v.mask['normal'][active].all(), 'clock or normal coverage')
    normal, _, _ = motion_split.split(past-v.point[:, None]-base, v.plane, v.normal)
    use = np.zeros(base.shape[:-1], bool)
    use[:, 2] = active
    return motion_split.restore(base, normal, use)


def sweep(v, active, after, q):
    """Return both sets of active-site bits in np.where(active) order, before scoring."""
    k = draw.K
    check(q.shape == (len(active), 2, active.shape[1], k) and q.dtype == np.float32
          and np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all(), 'OOF quantiles')
    out = []
    for h, selected in enumerate(active):
        if not selected.any():
            continue
        def repeat(x):
            return torch.as_tensor(x, dtype=torch.float32).expand(2*k, -1, -1)
        # Only 42 differs. Quantile i at 24 stays paired with quantile i at 36.
        n = torch.as_tensor(v.normal[h, selected], dtype=torch.float32)
        path = torch.from_numpy(q[h][:, selected]).permute(2, 0, 1)[..., None]*n
        near = torch.as_tensor(np.stack([v.motion['normal'][h, 2, selected],
                                         after[h, 2, selected]]), dtype=torch.float32)
        motion = torch.cat((path.repeat(2, 1, 1, 1), near.repeat_interleave(k, 0)[:, None]), 1)
        gap = material_model.clearance(repeat(v.point[h, selected]), motion, repeat(v.plane[h]),
                                       repeat(v.action[h]))
        check(torch.isfinite(gap).all(), 'nonfinite gap')
        out.append((gap < -.001).unflatten(0, (2, k)).permute(0, 3, 2, 1).numpy())
    return np.concatenate(out, axis=1)


def verify_risk(risk, ref):
    error = float(np.max(np.abs(risk.astype(float)-ref)))
    check(error <= 1.e-6 and np.array_equal(risk >= ws.ms.THRESHOLD, ref >= ws.ms.THRESHOLD),
          f'rank risk replay, max error {error}')
    return error


def replace_support(row, active, archived, before, after):
    """Validate the full grid, then change only masses whose path counts change."""
    expected = archived.swapaxes(1, 2)[active]
    mismatch = int(np.count_nonzero(expected != before))
    check(mismatch == 0, f'active diagonal replay, {mismatch} mismatches')
    identity = torch.from_numpy(row['source']).sigmoid().numpy()
    original = row['support']
    replay = identity[:, None]*archived.mean(-1, dtype=np.float32)
    error = float(np.max(np.abs(replay-original)))
    check(error <= 1.e-6 and np.array_equal(replay > 0, original > 0),
          f'rank support replay, max error {error}')
    old, new = (x.sum(-1, dtype=np.uint8) for x in (before, after))
    # Preserve exact archived FP32 ties at every unchanged mass.
    edited = original.copy()
    sites = edited.swapaxes(1, 2)
    change = new != old
    value = identity[active, None]*(new.astype(np.float32)/draw.K)
    sites[active] = np.where(change, value, sites[active])
    return edited, replay.max(-1), dict(support_error=error, changed=int(change.sum()),
                        added=int(((old == 0) & (new > 0)).sum()),
                        lost=int(((old > 0) & (new == 0)).sum()))


def laws(model, meta, arm, seed, fold, row):
    result = []
    for k in range(4):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        ck = witness_edit.checkpoint(model, meta, f'{arm}_{seed}_{k}', tr, te)
        law = ck['laws']['rank']
        check((ck['arm'], ck['seed'], ck['fold']) == (arm, seed, k)
              and all((row[key][te] == float(law[key].flatten()[0])).all()
                      for key in ('weight', 'bias')), 'rank fold law')
        result.append((te, law))
    return result


def predictions(model, meta, parent, old, grid, info, arm, panel, v, after, cases, checks):
    active = panel['masks_active']
    totals = {mode: {} for mode in MODES}
    for seed in ws.ms.SEEDS:
        name = f'{arm}_rank_{seed}.npz'
        check(digest(model/name) == meta['files'][name], 'rank prediction')
        with np.load(model/name) as z:
            row = dict(z)
        with draw.check_npz(parent, old, arm, seed) as z:
            ref = {k: z[k] for k in ('source', 'fixed', 'valid', 'delta')}
        ws.validate(row, ref, 'rank', panel['fold'])
        with draw.check_npz(grid, info, arm, seed) as z:
            q, archived = z['q'], fit.expected(z)
        check(np.array_equal(q[..., draw.K//2], ref['delta'])
              and np.array_equal(ref['valid'], v.mask['normal']), 'OOF median or validity')
        before, edited = sweep(v, active, after, q)
        support, replay_peak, audit = replace_support(row, active, archived, before, edited)
        law = laws(model, meta, arm, seed, panel['fold'], row)
        replay = qs.risk(replay_peak, row['fixed'], law)
        audit['risk_error'] = verify_risk(replay, row['risk'])
        # Keep archived ties for both branches when the original peak is intact.
        peak = support.max(-1)
        baseline = row['risk']
        changed = np.where(peak == row['support'].max(-1), baseline, qs.risk(peak, row['fixed'], law))
        checks[str(seed)] = audit
        for mode, mass, risk, bits in [('rank', row['support'], baseline, before),
                                       ('truth42', support, changed, edited)]:
            fields = ws.audit(dict(row, support=mass, risk=risk), panel['local'])
            fields['support'] = mass
            if mode == 'rank':
                fields['replay'] = replay
            for key, value in fields.items():
                if key not in totals[mode]:
                    totals[mode][key] = np.zeros_like(value, dtype=float)
                totals[mode][key] += value
            cases[f'{arm}_{mode}_{seed}_bits'] = np.packbits(bits, axis=-1)
            yield mode, str(seed), fields
    for mode, total in totals.items():
        mean = {k: x/len(ws.ms.SEEDS) for k, x in total.items()}
        verify_risk(mean['full'], mean['risk'])
        if mode == 'rank':
            checks['mean'] = dict(risk_error=verify_risk(mean['replay'], mean['risk']))
        yield mode, 'mean', mean


def paired(new, old, component):
    """Keep paired unit counts even when gains and losses cancel within a component."""
    a, b = ({k: v[k] for k in PAIRED} for v in (new, old))
    first, second = (ws.cs.component_sums(x, component) for x in (a, b))
    summary, detail = ws.ms.paired(a, b, first, second, component)
    return {k: dict(gain=r['gain'], loss=r['loss'], macro_delta=r['macro_delta'],
                    by_component={key: detail[k][key] for key in ('gain', 'loss')})
            for k, r in summary.items()}


def main(out, model, site, target, prep, clock, parent, grid, score):
    pin, meta, old, panel, pairs = ws.inputs(out, model, site, target, prep, clock, parent)
    check(pin == MODEL and pinned(out, grid) == ws.GRID and pinned(out, score) == SCORE,
          'M14 receipts')
    info, prior = [json.loads((folder/'done.json').read_bytes()) for folder in (grid, score)]
    check(info['parent'] == draw.PARENT and info['k'] == draw.K and prior['train'] == MODEL
          and digest(score/'cases.npz') == prior['files']['cases.npz'], 'M14 alignment')
    active, component = panel['masks_active'], panel['component']
    with np.load(prep/'public.npz') as z, np.load(clock/'material.npz') as teacher:
        v = ray_motion.estimate(z)
        check(np.array_equal(active, teacher['mask']) and active.sum() == 4065, 'material census')
        after = replace42(v, active, teacher['past'])
    cases = {k: panel[k] for k in ('code', 'component', 'contact', 'fold', 'masks_active', 'local')}
    cases.update(pairs, before42=v.motion['normal'][:, 2][active], after42=after[:, 2][active])
    methods, changes, checks = {}, {}, {}
    with np.load(score/'cases.npz') as saved:
        for arm in ARMS:
            methods[arm] = {m: {} for m in MODES}
            changes[arm], checks[arm], original = {}, {}, {}
            for mode, seed, row in predictions(model, meta, parent, old, grid, info, arm, panel,
                                                v, after, cases, checks[arm]):
                tag = f'{arm}_{mode}_{seed}_'
                fields = ws.ss.evidence(panel, pairs, row.pop('support'))
                values = ws.measurements(panel, pairs, row, fields)
                stat, counts, _ = ws.cs.summarize(ws.cs.component_sums(values, component))
                check(counts == prior['denominators'], 'matched units')
                report = {k: stat[k] for k in ('micro', 'macro')}
                methods[arm][mode][seed] = report
                if mode == 'rank':
                    original[seed] = values
                    verify_risk(row['risk'], saved[tag+'risk'])
                    check(np.array_equal(fields['picks'], saved[tag+'picks'])
                          and report == prior['methods'][arm][mode][seed], 'M14b score replay')
                else:
                    changes[arm][seed] = paired(values, original[seed], component)
                for key in ('risk', 'only', 'removed', 'separated', 'empty', 'fixed', 'full_peak'):
                    cases[tag+key] = row[key]
                for key in ('picks', 'mass', 'positive', 'physical_rank', 'contrast_rank'):
                    cases[tag+key] = fields[key]
            print(arm, methods[arm]['truth42']['mean']['micro'], flush=True)
    files = {'cases.npz': ws.signature_targets.save(out, 'cases.npz', **cases)}
    seal(out, model=MODEL, grid=ws.GRID, score=SCORE, parent=draw.PARENT, site=prior['site'],
         clock=prior['clock'], public=prior['public'], target=prior['target'], script=digest(Path(__file__)),
         arms=ARMS, seeds=ws.ms.SEEDS, threshold=ws.ms.THRESHOLD, files=files, checks=checks,
         active_centres=int(active.sum()), components=np.unique(component).tolist(),
         methods=methods, denominators=prior['denominators'], paired=changes,
         scope='Privileged F3 OOF diagnostic only. No inference, action execution or causal claim. '
         'Truth42 restores the past normal displacement at all verified active centres. '
         'Ranks at 24 and 36, all other sites, identity and calibration are frozen. '
         'Paired gains and losses compare truth42 against rank in component order. '
         'Macro delta is truth42 minus rank. Unchanged path counts and peaks retain archived '
         'FP32 support and probabilities. Packed bits follow active mask order, action, rank.',
         scoring='M14b micro counts except mean Brier. Macro averages supported component rates. '
         'Mean probabilities before threshold. Mean positive mass determines nominations. '
         'Active decisive requires alarm with all support and certified penetration alone, '
         'then no alarm after its removal. Physical masks are used only for this offline audit.')


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path, sys.argv[1:]))
