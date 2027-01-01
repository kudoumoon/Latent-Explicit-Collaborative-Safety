"""M85. Exact substitutions at the frozen M23 terminal interface. F3 dev only."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from . import azimuth as az, last_read as last, consequence_score as cs, probe_edit
from .leverage import check, load, pinned, digest, seal, SEEDS, ARMS
from .signature_targets import save

w = az.w
BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1
WEIGHTS = np.array([1/4, 1/12, 1/12, 1/4])


def decompose(y):
    """Each column is an average marginal change over all arrival orders."""
    check(y.shape[-1] == 16, 'incomplete game')
    y = y.astype(float)
    terms = []
    for j in range(4):
        src = np.flatnonzero(BITS[:, j] == 0)
        d = y[..., src+(1 << j)] - y[..., src]
        terms.append(d @ WEIGHTS[BITS[src].sum(1)])
    phi = np.stack(terms, -1)
    check(np.max(abs(phi.sum(-1)-y[..., -1]+y[..., 0])) < 1.e-12, 'efficiency')
    return phi


def masks(pn, row):
    check(pn.dtype == bool and not (pn[0] & pn[1]).any(), 'overlap')
    pool = np.flatnonzero(pn.any(0))
    rng = np.random.default_rng([8501, int(row)])
    m = np.broadcast_to(pn[0], (33, pn.shape[1])).copy()
    for k in range(1, 33):
        m[k, pool] = rng.permutation(m[0, pool])
    valid = pn.any(0)
    parts = np.stack([m, valid & ~m, np.broadcast_to(~valid, m.shape)], 1)
    check((parts.sum(1) == 1).all() and (parts.sum(-1) == parts[0].sum(-1)).all(),
          'partition sizes')
    return parts


def read(peak, fixed, face, law):
    # Preserve the training pipeline's order of FP32 casts, including 1-fixed.
    point = expit(peak.astype(float)*law[:, 0]+law[:, 1]).astype(np.float32).astype(float)
    risk = (fixed[..., None]+(1.-fixed[..., None])*point).mean(-1)
    return risk, (risk >= .5) | face


def evaluate(parts, hit, source, law, fixed, face):
    # End order is legal, danger (or the same histories on the alternate action).
    check(source.shape[:2] == (2, 3) and hit.shape == (2, source.shape[-1])
          and np.isfinite(source).all() and (source >= 0).all(), 'source shape')
    values = hit[:, None]*source
    peak = np.max(np.broadcast_to(values, (*parts.shape[:2], *values.shape)),
                  where=parts[:, :, None, None], axis=-1, initial=0.)
    # [draw,region,end,seed] -> [draw,coalition,seed]
    chosen = np.where(BITS[None, :, :3, None], peak[:, None, :, 1], peak[:, None, :, 0])
    risk, alarm = read(chosen.max(2), fixed[BITS[:, 3]], face[BITS[:, 3]], law)
    # Delete P, keep only P, delete all point pathways at danger-history endpoint.
    edits = np.stack([peak[:, 1:, 1].max(1), peak[:, 0, 1], np.zeros_like(peak[:, 0, 1])], 1)
    edited, flags = read(edits, fixed[1:], face[1:], law)
    count = (parts[:, :, None] & hit).sum(-1)
    return dict(risk=risk, alarm=alarm, phi=decompose(alarm), psi=decompose(risk),
                edit=edited, flags=flags, peak=peak, count=count, fixed=fixed, face=face)


def replay(out, model, ref, density):
    pins = last.lev.fs.PINS
    check(pinned(out, density) == last.os.op.al.transfer.PINS['density'], 'density')
    info = json.loads((density/'done.json').read_bytes())
    base = {}
    with load(out, model, pins['model']) as m, load(out, ref, pins['fit']) as t:
        ids = m['ids']
        check(np.array_equal(ids, np.flatnonzero(t['eligible'])) and
              np.array_equal(ids[:39], np.arange(39)), 'eligible')
        src = np.stack([t[f'source_{s}'][ids] for s in SEEDS])
        fold = t['fold']
        fixed = t['fixed_prob'][ids]
        for arm in ARMS:
            hit = last.final_hits(m, t, ids, arm)
            face = t[arm+'__hit'][ids].any(-1)
            law = []
            for seed in SEEDS:
                v, b = last.lev.pl.ch.sh.read_law(density, info, f'{arm}_{seed}', fold)
                law.append((v[ids], b[ids]))
            risk, alarm = cs.estimate([hit]*3, src, law, fixed, face)
            err = float(np.abs(m[arm+'_risk']-risk).max())
            check(err <= 1.e-6 and alarm.size == 5508 and np.array_equal(alarm, m[arm]), 'M23')
            base[arm] = dict(hit=hit[:39], face=face[:39], risk=risk[:39], alarm=alarm[:39],
                             law=np.array(law).transpose(2, 0, 1)[:39], error=err)
    return base, ids, fold[:39], src[:, :39].transpose(1, 0, 2), fixed[:39]


def labels(out, core, site, data, ids, fold):
    sens, public = w.ir.public_inputs(data)
    check(np.array_equal(ids, sens), 'sensor order')
    with w.ig.pp.artifact(out, core, w.PARENT, 'physical.npz') as z:
        swaps, alt = z['swaps'], z['alt']
        group = z['component'][:39]
        check(np.array_equal(z['fold'][:39], fold) and np.array_equal(ids, z['ids']), 'fold')
    with w.ig.pp.artifact(out, site, w.ig.pp.SITE, 'sites.npz') as z:
        check(np.array_equal(swaps, z['swap']) and np.array_equal(z['fold'], fold), 'site')
        code = z['code']
        contact = z['contact']
        truth = probe_edit.classify(z['masks_active'][:, None], z['lower_m'], z['upper_m'])
    end = np.array([az.digest_frame(public, h) for h in range(39)])
    h, a, j, b = swaps.T
    good = np.flatnonzero(alt >= 0)
    check(len(h) == 90 and len(good) == 58 and (a == b).all() and (end[h] == end[j]).all()
          and (fold[h] == fold[j]).all() and (group[h] == group[j]).all()
          and np.array_equal(public['action'][h], public['action'][j])
          and (code[h, a] == 2).all() and (code[j, a] == 0).all(), 'pair')
    other = alt[good]
    x = public['action'][h[good]]
    r = np.arange(len(good))
    u, v = x[r, a[good]], x[r, other]
    check((np.linalg.norm(u-v, axis=1) > 1.e-6).all() and
          np.max(abs(np.linalg.norm(u, axis=1)-np.linalg.norm(v, axis=1))) <= 1.e-6
          and (code[h[good], other] == 0).all() and (code[j[good], other] == 0).all(),
          'alternate')
    two = w.s.region_masks(truth[h, a], truth[j, a], swaps)[:, :2]
    _, four = w.field.labels(truth, np.ones((39, 1560), bool), swaps, alt, good)
    return swaps, alt, group[h], contact[j, a], two, good, four

def main(out, model, ref, density, data, core, site):
    base, ids, fold, source, fixed = replay(out, model, ref, density)
    swaps, alt, group, contact, two, good, four = labels(out, core, site, data, ids, fold)
    archive, ledger = {}, {}
    for panel, rows, pair in [('pair', np.arange(90), two), ('cross', good, four)]:
        records = []
        for i, pn in zip(rows, pair, strict=True):
            h, a, j, _ = swaps[i]
            ix = [j, h]
            parts = masks(pn, i)
            rec = dict(index=int(i), size=parts[0].sum(-1).tolist(),
                       unchanged=int((parts[1:, 0] == parts[0, 0]).all(1).sum()))
            for arm, z in base.items():
                check(np.array_equal(z['law'][h], z['law'][j]), 'different law')
                rec[arm] = []
                for q in ([a] if panel == 'pair' else [a, alt[i]]):
                    game = evaluate(parts, z['hit'][ix, q], source[ix], z['law'][h],
                                    fixed[ix, q], z['face'][ix, q])
                    check((game['alarm'][:, [0, 15]] == z['alarm'][ix, q]).all() and
                          abs(game['risk'][:, [0, 15]]-z['risk'][ix, q]).max() < 1.e-10,
                          'endpoints')
                    for key, arr in game.items():
                        archive.setdefault(f'{panel}_{arm}_{key}', []).append(arr)
                    v = {key:arr[0].tolist() if key not in ('fixed', 'face') else arr.tolist()
                         for key, arr in game.items()}
                    v.update(random_drop=int((game['alarm'][1:, -1] & ~game['flags'][1:, 0]).sum()),
                             random_phi=float(game['phi'][1:, 0].mean()),
                             random_psi=float(game['psi'][1:, 0].mean()))
                    rec[arm].append(v)
            records.append(rec)
        ledger[panel] = records
    sha = save(out, 'games.npz', **{k:np.stack(v) for k,v in archive.items()})
    seal(out, files={'games.npz':sha}, script=digest(Path(__file__)),
         model=pinned(out, model), fit=pinned(out, ref), density=pinned(out, density),
         core=w.PARENT, site=w.ig.pp.SITE, inputs=digest(data/'done.json'),
         error={k:v['error'] for k,v in base.items()}, swaps=swaps.tolist(), alt=alt.tolist(),
         component=group.tolist(), contact=contact.tolist(), report=ledger,
         scope='Development endpoint games. Legal history first. No new observation or training.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
