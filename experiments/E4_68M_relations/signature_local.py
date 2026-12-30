"""M11b conditional local Brier and whole-centre matches. OUT MODEL SITE PREP.

Reconstruct each archived support for verification only. Score the mass carried
by penetrating paths before membership weighting, pooling or calibration.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import material_score as ms, probe_edit, signature_targets, transport_basis as tb
from .curve_fit import pinned
from .signature_fit import ARMS

MODEL = '8e19208db617212dcb402daff3fdb0d95768e51e856ffde7e301897c41f0e721'
SEEDS = ms.SEEDS
SCOPES = ('all', 'constant', 'disputed')
# Single-precision softmax, five nonnegative summands and a sigmoid product.
# A relative check also rejects a transition to or from zero at tiny support.
RTOL = 1.e-6


def inputs(out, model, site, prep):
    check(pinned(out, model) == MODEL and pinned(out, site) == probe_edit.SITE, 'receipts')
    meta = json.loads((model/'done.json').read_bytes())
    info = json.loads((site/'done.json').read_bytes())
    check(meta['site'] == probe_edit.SITE and meta['arms'] == list(ARMS)
          and meta['seeds'] == list(SEEDS) and meta['paths'] == list(tb.PATHS)
          and digest(prep/'public.npz') == meta['public']
          and digest(site/'sites.npz') == info['files']['sites.npz'], 'input editions')
    with np.load(prep/'public.npz') as src:
        bank = tb.build(src, 'cpu')
    with np.load(site/'sites.npz') as z:
        active = z['masks_active']
        label = signature_targets.target(active, z['lower_m'], z['upper_m'])
        component = z['component']
    valid = bank.valid.numpy()
    check(active.shape == valid.shape and not (active & ~valid).any()
          and label.shape == bank.gap.shape[:-1] and component.shape == (len(active),)
          and torch.isfinite(bank.gap).all().item(), 'measurement coverage')
    return meta, bank, active, label, component


def reconstruct(bits, available, valid, weights, source, support, arm):
    """All positions, including unlabelled ones, enter the CPU/GPU support audit."""
    check(weights.shape == available.shape and source.shape == valid.shape
          and support.shape == bits.shape[:-1] and bits.shape[2:] == weights.shape[1:]
          and all(x.dtype == np.float32 and np.isfinite(x).all()
                  for x in (weights, source, support)), 'prediction fields')
    check((weights >= 0).all() and not weights[valid[..., None] & ~available].any()
          and (support >= 0).all() and (support <= 1).all(), 'invalid path or support mass')
    # The normal-only control has zero mass when this path is unavailable.
    expected = available[..., tb.PATHS.index('normal')] if arm == 'normal' else valid
    total = weights.sum(-1, dtype=float)
    check(np.allclose(total[valid], expected[valid], rtol=RTOL, atol=0), 'path sum')
    mass = np.einsum('hasp,hsp->has', bits, weights, dtype=np.float64)
    rebuilt = mass * ms.probability(source)[:, None] * valid[:, None]
    peak = rebuilt.max(-1)
    archived = support.max(-1)
    delta = np.abs(rebuilt-support)
    changed = delta > RTOL*support.astype(float)
    peak_delta = np.abs(peak-archived)
    if changed.any() or (peak_delta > RTOL*archived.astype(float)).any():
        at = np.unravel_index(np.where(changed, delta, -1.).argmax(), delta.shape)
        raise ValueError(f'{arm} support mismatch at {at}: CPU {rebuilt[at]}, '
                         f'archive {support[at]}, {changed.sum()} sites, '
                         f'max peak difference {peak_delta.max()}')
    audit = dict(max_support_delta=float(delta.max()), max_peak_delta=float(peak_delta.max()),
                 max_weight_delta=float(np.abs(total[valid]-expected[valid]).max()))
    return mass, audit


def predictions(model, meta, bank, arm, active, known):
    bits = (bank.gap < -.001).numpy()
    available, valid = bank.available.numpy(), bank.valid.numpy()
    by_seed = []
    for seed in SEEDS:
        name = f'{arm}_{seed}.npz'
        check(digest(model/name) == meta['files'][name], name+' hash')
        with np.load(model/name) as z:
            weights = z['weights']
            print('checking', name, flush=True)
            mass, audit = reconstruct(bits, available, valid, weights, z['source'], z['support'], arm)
        local = mass.transpose(0, 2, 1)[active]
        # Reduction order can affect a 0.5 tie. The GPU saved only the product
        # with membership. This comparison uses CPU float32 for the second sum.
        single = (bits.transpose(0, 2, 1, 3)[active]*weights[active][:, None]).sum(-1)
        audit['fp32_changed_known'] = int((((single >= .5) != (local >= .5)) & known).sum())
        by_seed.append(local)
        yield str(seed), local, audit
    yield 'mean', np.mean(by_seed, axis=0), None


def totals(label, mass, use):
    """Additive statistics on [centre, action]. Empty centres never match."""
    positive = use & (label == 1)
    negative = use & (label == 0)
    errors = use & ((mass >= .5) != label)
    squared = np.square(mass-label)
    counts = use.sum(1)
    present = counts > 0
    has_hit = positive.any(1)
    matched = present & ~errors.any(1)
    centre_sum = (np.where(use, squared, 0.).sum(1)[present]/counts[present]).sum()
    return dict(positive=int(positive.sum()), negative=int(negative.sum()),
                positive_sse=float(squared[positive].sum()), negative_sse=float(squared[negative].sum()),
                missed=int((positive & errors).sum()), false=int((negative & errors).sum()),
                ties=int(((mass == .5) & use).sum()), centres=int(present.sum()),
                matched=int(matched.sum()), positive_centres=int(has_hit.sum()),
                positive_matched=int((matched & has_hit).sum()), centre_brier_sum=float(centre_sum))


def report(row):
    pos, neg = row['positive'], row['negative']
    n, centres = pos+neg, row['centres']
    yes, no = row['positive_sse'], row['negative_sse']
    counts = {k:v for k,v in row.items() if not k.endswith(('_sse', '_sum'))}
    return dict(**counts, n=n, brier=(yes+no)/n if n else None,
                positive_brier=yes/pos if pos else None, negative_brier=no/neg if neg else None,
                centre_brier=row['centre_brier_sum']/centres if centres else None)


def summarize(label, mass, disputed, component):
    check(label.shape == mass.shape == disputed.shape and np.isin(label, [-1, 0, 1]).all()
          and component.shape == (len(label),) and np.isfinite(mass).all()
          and (mass >= 0).all() and (mass <= 1+RTOL).all(), 'local fields')
    known = label >= 0
    methods, by_component = {}, []
    for scope, use in zip(SCOPES, (known, known & ~disputed, known & disputed), strict=True):
        row = totals(label, mass, use)
        methods[scope] = report(row)
        parts = []
        for key in np.unique(component):
            idx = component == key
            parts.append(list(totals(label[idx], mass[idx], use[idx]).values()))
        check(np.allclose(np.sum(parts, axis=0), list(row.values()), rtol=1.e-12, atol=1.e-12),
              'component reconciliation')
        by_component.append(parts)
    return methods, np.asarray(by_component), list(row)


def main(out, model, site, prep):
    meta, bank, active, labels, component = inputs(out, model, site, prep)
    rows, centres = np.where(active)
    ids = component[rows]
    label = labels.transpose(0, 2, 1)[active]
    bits = (bank.gap < -.001).numpy().transpose(0, 2, 1, 3)[active]
    available = bank.available.numpy()[active, None, :]
    disputed = (bits & available).any(-1) & (~bits & available).any(-1)
    methods, audit, records, by_component = {}, {}, {}, {}
    for arm in ARMS:
        methods[arm] = {}
        for seed, mass, drift in predictions(model, meta, bank, arm, active, label >= 0):
            tag = f'{arm}_{seed}'
            if drift is not None:
                audit[tag] = drift
            result, parts, fields = summarize(label, mass, disputed, ids)
            methods[arm][seed] = result
            records[tag+'_mass'] = mass
            records[tag+'_totals'] = parts
            if seed == 'mean':
                summaries = [report(dict(zip(fields, item, strict=True))) for item in parts[0]]
                by_component[arm] = dict(brier=[v['brier'] for v in summaries],
                                         matched=[int(v['matched']) for v in summaries])
        print(arm, methods[arm]['mean'], flush=True)
    path = out/'local.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, rows=rows, centres=centres, label=label, disputed=disputed,
                            component=ids, ids=np.unique(ids), fields=fields, scopes=SCOPES, **records)
    seal(out, train=MODEL, site=probe_edit.SITE, public=meta['public'], script=digest(Path(__file__)),
         arms=ARMS, seeds=SEEDS, files={path.name:digest(path)}, methods=methods, audit=audit,
         valid_centres=int(bank.valid.sum()), active_centres=len(rows), actions=label.shape[1],
         unresolved=int((label < 0).sum()), components=np.unique(ids).tolist(), support_rtol=RTOL,
         mean_all_by_component=by_component,
         threshold=.5, scope='F3 development OOF. Conditional on a true active centre. '
         'Raw path weights summed in float64, with no membership or calibration. '
         'Mean averages masses before scoring. Strict bounds upper below -1 mm or lower above '
         '+1 mm. Disputed requires both outcomes among available paths. Brier weights bits '
         'equally, centre_brier averages within each nonempty centre first. Matched requires '
         'all selected known bits at that centre to agree at >= 0.5. This need not be one '
         'realizable path. Per-arm and seed _totals axes in local.npz are scopes, ids, fields. '
         'Support audit covers all positions and action peaks. fp32_changed_known compares '
         'CPU float32 and float64 reductions on known bits. No execution or permission.')


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path, sys.argv[1:]))
