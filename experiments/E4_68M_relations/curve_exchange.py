"""M5. Freeze recipient maps and geometry. Intervene at the input of the action kernel."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import witness_fit
from . import curve_fit as fit, curve_score as score, witness_edit as edit, witness_path as path
from .curve_model import ARMS, Curve, read, relative
from .train import f, inputs, setup, seal
from .witness import readout

SLOTS = ('early', 'terminal', 'joint')
SITES = ('base', 'matched', 'clear', 'whole')
COVARIATES = ('valid_count', 'weight', 'distance_m', 'clock', 'inbound_mass', 'coefficient_rms')


def alternate(net, bank, x):
    """Both descriptors are contextual. Swap entire input slots before gating destinations."""
    f.check(bank.ndim == 4 and bank.shape[:2] == (2, 5), 'slot pair')
    other = bank.flip(0)
    early = torch.cat((other[:, :-1], bank[:, -1:]), 1)
    last = torch.cat((bank[:, :-1], other[:, -1:]), 1)
    base, a, b, c = [net.encode(h, *x[:3]) for h in (bank, early, last, other)]
    if net.arm in ('single', 'geometry'):
        f.check(torch.equal(a, base) and torch.equal(c, b), 'early dependence')
    if net.arm == 'geometry':
        f.check(torch.equal(c, base), 'geometric content effect')
    return base, (a, b, c)


def splice(base, donor, ids):
    z = base.clone()
    z.index_copy_(1, ids, donor.index_select(1, ids))
    return z


def paired(x, coeff, masks, d, fixed, law):
    base, donors = coeff
    center, action, valid = x[3:]
    dist, clock, _ = relative(center, action[:, d:d+1])
    idx, w = x[1][:, :4].long().clamp_min(0), x[2][:, :4]
    mass = torch.zeros_like(valid, dtype=w.dtype).scatter_add_(
        1, idx.flatten(1), w.flatten(1))
    sites = [torch.as_tensor(masks[k], device=base.device, dtype=torch.long)
             for k in ('matched', 'clear')]
    f.check(len(sites[0]) == len(sites[1]) > 0 and
            torch.cat(sites).unique().numel() == 2*len(sites[0]), 'control masks')
    original = read(center, action, valid, base)
    prob = original['support'][:, d].softmax(-1)
    curves, details, allocation = [], [], []
    for donor in donors:
        change = (donor-base).square().mean(-1)
        details.append(torch.stack([torch.stack((
            valid[:, ix].sum(-1).to(prob), prob[:, ix].sum(-1), dist[:, 0, ix].mean(-1),
            clock[:, 0, ix].mean(-1), mass[:, ix].mean(-1), change[:, ix].mean(-1).sqrt()
        ), -1) for ix in sites]))
        fields = [splice(base, donor, ix) for ix in sites] + [donor]
        values = [original['gap']]
        direct = [torch.zeros_like(values[0])]
        for z in fields:
            current = read(center, action, valid, z)
            values.append(current['gap'])
            # Gap drop from modifying local responses, weighted after the change.
            direct.append((current['support'].softmax(-1)
                           * (original['local']-current['local'])).sum(-1))
        curves.append(torch.stack(values))
        allocation.append(torch.stack(direct))
    gap = torch.stack(curves).cpu()
    pred = readout(-gap[..., None]/fit.grid.SCALE_M, fixed.expand_as(gap), law)
    state = pred['state']
    f.check(torch.allclose(state.sum(-1), torch.ones_like(gap), rtol=0., atol=1.e-6)
            and torch.allclose(state[..., 1]+state[..., 3], fixed.sigmoid().expand_as(gap),
                               rtol=0., atol=1.e-6), 'probability or fixed drift')
    direct = torch.stack(allocation).cpu()
    redistributed = gap[:, :1]-gap-direct
    result = torch.stack((-gap, pred['risk'], pred['active'], direct, redistributed), -1)
    return result.numpy(), torch.stack(details).cpu().numpy()


def measures(z, panel, code):
    """Seeds, pairs, slots, locations, histories, actions, scores."""
    alt = np.array([bool(t[4]) for t in panel])
    actions = np.array([[t[3], t[4][0] if t[4] else t[3]] for t in panel])
    ids = np.array([[t[1], t[2]] for t in panel])
    owner = code[ids, actions[:, 1:]]
    f.check((code[ids, actions[:, :1]] == [2, 0]).all(), 'primary source order')
    selected = np.take_along_axis(z, actions[None, :, None, None, None, :, None], axis=5)
    result = {}
    for slot, name in enumerate(SLOTS):
        v = edit.swap.levels(selected[:, :, slot])
        # Contributions are stored as increases in negative gap relative to base.
        # Their contrasts must add to the contrast of negative gap.
        variables = dict(negative_gap_m=v[..., 0], risk=v[..., 1], active=v[..., 2],
                         alarm=(v[..., 1] >= .5).astype(float),
                         gap_alarm=(v[..., 0] > .001).astype(float),
                         content_m=v[..., 3], redistribution_m=v[..., 4])
        for key, value in variables.items():
            comp = path.contrasts(value, alt, owner[:, 0] != owner[:, 1])
            whole = value[:, :, 0]-value[:, :, 3]
            comp['whole'] = whole[:, :, 0, 0]-whole[:, :, 1, 0]
            for metric in ('matched', 'clear', 'net', 'whole', 'unchanged_selective',
                           'active_switch_selective'):
                result[name+'_'+key+'_'+metric] = comp[metric]
    return result


def contrast(stats, panel):
    component = np.array([r[0] for r in panel])
    results = {}
    for arm, rows in stats.items():
        def summary(a):
            return path.summarize(a, component)
        entry = results[arm] = {k: summary(v) for k, v in rows.items()}
        if arm != 'curve':
            for k, v in rows.items():
                if k.endswith(('_net', '_unchanged_selective', '_whole')):
                    entry['curve_minus_'+k] = summary(stats['curve'][k]-v)
    return results


def replay(training, meta, net, saved, k, mask, arm, seed, x, bank):
    tr, te = (np.flatnonzero(mask[c]) for c in ('core', 'test_core'))
    ckpt = edit.checkpoint(training, meta, f'{arm}_{seed}_{k}', tr, te)
    f.check((ckpt['arm'], ckpt['seed'], ckpt['fold']) == (arm, seed, k), 'model identity')
    net.load_state_dict(ckpt['state'])
    raw = fit.predict(net, x, bank, te)
    fixed = torch.from_numpy(saved['fixed'])
    law = ckpt['readout']
    scaled = -raw['gap'][..., None]/fit.grid.SCALE_M
    for key, val in {**raw, **readout(scaled, fixed[te], law)}.items():
        if key != 'active':
            f.check(np.array_equal(val.numpy(), saved[key][te]), 'replay '+key)
    return te, fixed, law


@torch.no_grad()
def main(out, data, group, prep, cap, target, owners, field, geo, training, reference, roster, *, network=Curve):
    pin, meta, _, labels, code, bounds, _ = score.inputs(out, prep, target, owners, training)
    f.check(meta.get('architecture', 'Curve') == network.__name__, 'architecture receipt')
    info, device = inputs(prep, cap), setup()
    f.check(meta['capture'] == f.sha(cap/'done.json') and
            fit.pinned(out, reference) == meta['fixed_from'], 'frozen reference')
    bank = f.hidden(cap, info['index'], device)
    common, graph, _, masks, _ = witness_fit.prepare(data, group, prep, field, geo, device)
    with np.load(prep/'public.npz') as z:
        measured = fit.view(z, device)
    with np.load(data/'targets.npz') as z:
        component = z['component'][:39]
    original = json.loads((reference/'done.json').read_bytes())
    rows, panels = edit.cases(reference, original, roster, component, bank)
    with (out/'roster.json').open('x') as fp:
        json.dump(rows, fp, allow_nan=False)
    files = {'roster.json': f.sha(out/'roster.json')}
    f.write(out, 'labels', dict(code=code, contact=labels['contact'], bounds=bounds,
                               component=component), files)
    saved, drift, diagnostics = {k: {} for k in panels}, {}, {}
    for arm in ARMS:
        records = {k: [] for k in panels}
        for seed in f.SEEDS:
            name = f'{arm}_{seed}.npz'
            old = score.read(training/name, meta['files'][name])
            f.check(np.array_equal(old['fixed'], fit.anchor(reference, original, seed).numpy()),
                    'fixed branch')
            maps = {k: {} for k in panels}
            for k, mask in enumerate(masks):
                x = (common[0], *graph[k], measured.center, measured.actions, measured.valid[:, -1])
                net = network(arm).to(device).eval()
                te, fixed, law = replay(training, meta, net, old, k, mask, arm, seed, x, bank)
                cache = {}
                for key, cases in panels.items():
                    for i, (_, h, j, d, _, sites) in enumerate(cases):
                        if h not in te:
                            continue
                        f.check(j in te, 'cross-fold pair')
                        pair = [h, j]
                        obs = witness_fit.batch(x, pair)
                        if (h, j) not in cache:
                            coeff = alternate(net, bank[pair], obs)
                            whole = read(*obs[3:], coeff[1][-1])['gap']
                            direct = net(bank[[j, h]], obs)['gap']
                            f.check(torch.equal(whole, direct), 'full swap')
                            cache[h, j] = coeff
                        maps[key][i] = paired(obs, cache[h, j], sites, d, fixed[pair], law)
            for key, choices in panels.items():
                if not choices:
                    continue
                z, u = (np.stack(a) for a in zip(*(maps[key][i] for i in range(len(choices))),
                                                strict=True))
                base = z[:, 0, 0]
                pair = np.array([[r[1], r[2]] for r in choices])
                gap, risk = -old['gap'][pair], old['risk'][pair]
                err = float(max(abs(base[..., 0]-gap).max(), abs(base[..., 1]-risk).max()))
                f.check(err < 1.e-5 and np.array_equal(base[..., 1] >= .5, risk >= .5)
                        and np.array_equal(base[..., 0] > .001, gap > .001), 'matched drift')
                drift[f'{key}_{arm}_{seed}'] = err
                records[key].append((z, u))
            print('verified', arm, seed, flush=True)
        for key, record in records.items():
            if not record:
                continue
            z, u = (np.stack(a) for a in zip(*record, strict=True))
            f.write(out, key+'_'+arm, dict(response=z, covariates=u), files)
            saved[key][arm] = measures(z, panels[key], code)
            diagnostics[key+'_'+arm] = u.mean((0, 1, 4), dtype=float).tolist()
    reports = {k: contrast(saved[k], rows) if rows else {} for k, rows in panels.items()}
    seal(out, files=files, train=pin, roster=edit.EDIT, reference=meta['fixed_from'],
         sizes={key: len(r) for key, r in panels.items()}, effects=reports, drift=drift,
         covariates=diagnostics, levels=edit.swap.LEVELS, slots=SLOTS, sites=SITES,
         axes=COVARIATES, peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved(), scope='Frozen geometry and maps. '
         'Exchange whole contextual HY slots, restrict coefficients at readout destinations. '
         'Not raw-token localization, execution, or real-time intervention. '
         'Covariates ordered by slot, matched or clear, then axes. Same legal status '
         'does not imply identical continuous clearance. Training-side OOF only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
