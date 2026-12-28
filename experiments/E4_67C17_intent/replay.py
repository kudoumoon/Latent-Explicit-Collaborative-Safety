"""C17-F. Test single-command inference and a second historical address policy."""
import io
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C5_value.signals import tensor
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from experiments.E4_67C16_value import controlled as d
from . import feedback as fb, intent, transfer as c, mechanism as m


def load(folder, pin, name, fields=None):
    meta = check(folder, pin)
    with np.load(io.BytesIO(_checked(folder/(name+'.npz'), meta[name])), allow_pickle=False) as f:
        return {k: f[k] for k in (f.files if fields is None else fields)}


def raw_control(root, a, matched):
    hy = c.Archive(root, 's67c4gpu1')
    panel = c.Archive(root, 's67c4scene1')
    for j, i in enumerate(a['i'] if matched else range(5, 108, 6)):
        obs = c.old_observation(panel.read(f'{i:03d}.npz'))
        p = f'{i:03d}.pt'
        h = tensor(hy.folder/p, hy.pins[p], (4, 30, 52, 2048)).float().numpy()
        for s in (0, 1):
            ids = a['ids'][j, s]
            y, x = divmod(int(ids[0]), 26)
            v, u = np.indices((96, 96))
            v, u = v+32*y, u+32*x
            xyz = d.unproject(u, v, obs['old'][v, u], a['pose'][j])
            mask = d.support(xyz, a['axes'][j, s], d.LENGTHS[-1]).reshape(96, 96)
            weights = mask.reshape(6, 16, 6, 16).mean((1, 3))
            z = m.local_contrast(h, weights, ids, matched)
            require(np.array_equal(z, a['H'][j, s]), 'C4 feature regression')
            a['H'][j, s] = z


def singles(root, folder, profile):
    pin = m.RECEIPTS[profile]
    a = load(folder, pin, 'observed')
    matched = profile != 'D'
    if profile == 'A':
        panel = d.Archive(root, 'panel')
        a['axes'] = np.stack([panel.numeric(f'{i:03d}.npz', ('dep', 'old', 'axes', 'loc'))['axes']
                              for i in range(d.N)])
        readers = [m.Reader.load(folder, profile, k) for k in range(6)]
    else:
        raw_control(root, a, matched)
        readers = [m.Reader.load(folder, profile)]
    dims = a['base'].shape
    rows = {k: np.empty(dims, dtype=typ) for typ, fields in (
        (bool, ('alert', 'conflict', 'retain', 'request')),
        (float, ('risk',)), (int, ('rank', 'tile'))) for k in fields}
    for i, s, j in np.ndindex(dims):
        reader = readers[i//28 if profile == 'A' else 0]
        axis, ids = a['axes'][i, s], a['ids'][i, s]
        motion = axis*fb.LENGTH[j]
        args = {}
        if matched:
            args = dict(coarse=a['low'][i, s, :, :j+1], reference=a['low'][i, s, :, -1])
        lead = m.ask(reader, motion, axis=axis, ids=ids, old_gap=a['gap'][i, s, :, :j+1],
                     old_count=a['old'][i, s, :, :j+1], base=a['base'][i, s, j],
                     contrast=a['H'][i, s], matched=matched, **args)
        require(lead.movement == tuple(motion) and lead.requires_new_observation != matched
                and set(lead.ranking) == set(ids), 'movement or address rewrite')
        for key in rows:
            rows[key][i, s, j] = (np.argmax(ids == lead.tile) if key == 'rank'
                                  else getattr(lead, key))
    keys = ('risk', 'rank', 'request', 'alert', 'conflict')
    ref = load(folder, pin, 'requests', ['H_'+k for k in keys])
    err = float(np.max(abs(rows['risk']-ref['H_risk'])))
    require(err <= 1.e-10 and all(np.array_equal(rows[k], ref['H_'+k]) for k in keys[1:]),
            'single vs batch')
    audit = dict(commands=int(rows['risk'].size), max_error=err, queries=int(rows['request'].sum()),
                 retains=int(rows['retain'].sum()), executable=int(rows['request'].sum()) if matched else 0)
    return a, rows, audit


def policies(a, rows):
    passed = a['base'] == 'PASS'
    selected, rank = rows['request'], rows['rank']
    require(not (selected & ~passed).any(), 'requests outside original PASS')
    out = dict(original=(selected, rank))
    ref = a['low'][..., -1]
    for name, visual in [('H', a['H']), ('geometry', np.zeros_like(a['H'])),
                         ('RGB', a['RGB']), ('opposite', a['H'][:, ::-1])]:
        choice = np.array([[m.maintain(t, z, q) for t, z, q in zip(b, h, ids, strict=True)]
                           for b, h, ids in zip(ref, visual, a['ids'], strict=True)])
        k = np.broadcast_to(choice[:, :, None], passed.shape)
        req = (selected | (k != 4)) & passed
        out[name] = req, k
        if name == 'H':
            out['address_only'] = selected, k
            out['trigger_only'] = req, rank
            out['every_pass'] = passed, k
    return {k+'_'+name: v for k, pair in out.items()
            for name, v in zip(('request', 'rank'), pair, strict=True)}


def expectation(base, original, selected, hits, groups):
    """Uniform sampling without replacement within group and command length."""
    total = 0.
    for g in np.unique(groups):
        for j in range(3):
            available = (groups[:, None] == g) & base[..., j] & ~original[..., j]
            n = (available & selected[..., j]).sum()
            if n:
                total += n*hits[..., j][available].mean()
    return float(total)


def assessment(a, plan, proof, truth, groups):
    base = a['base']
    orig = plan['original_request']
    missed = (truth == 'PENETRATION') & (base == 'PASS')
    result, archive = {}, {}
    for k in (key[:-8] for key in plan if key.endswith('_request')):
        selected = plan[k+'_request']
        rank = plan[k+'_rank']
        hit = np.take_along_axis(proof, rank[:, :, None], 2).squeeze(2)
        final = fb.certify(base, selected, hit, np.ones_like(hit))
        corrected = missed & (final == 'REJECT')
        fixed = (hit & missed)
        before = archive.get('original')
        row = dict(queries=int(selected.sum()), added=int((selected & ~orig).sum()),
                   added_without_coarse=int((selected & ~orig &
                                             (a['low'][..., -1].max(-1, keepdims=True) == 0)).sum()),
                   unasked=int((missed & ~selected).sum()),
                   wrong_address=int((missed & selected & ~hit).sum()),
                   unavailable=int((missed & ~proof.any(2)).sum()),
                   fixed_by_group=[int(corrected[groups == g].sum()) for g in np.unique(groups)],
                   new_cases=np.argwhere(corrected & ~orig).tolist(),
                   uniform_address_expected=float((selected*missed*proof.mean(2)).sum()),
                   expected_fixed_random_extra=float((orig & fixed).sum())+expectation(
                       base == 'PASS', orig, selected, fixed, groups),
                   **d.counts(truth, base, final))
        if before is not None:
            row.update(gains=int((corrected & (before == 'PASS')).sum()),
                       losses=int((missed & (before == 'REJECT') & (final == 'PASS')).sum()))
        result[k] = row
        archive[k] = final
    return result, archive


def main(out, root, bank, *paths):
    import torch
    torch.set_num_threads(1)
    parents = dict(zip(('A', 'C', 'D'), paths, strict=True))
    checks, saved, requests, historical = {}, {}, {}, {}
    for key, folder in parents.items():
        a, rows, checks[key] = singles(root, folder, key)
        historical[key] = a
        saved.update({key+'_'+n: val for n, val in rows.items()})
        if key != 'D':
            requests[key] = policies(a, rows)
            saved.update({key+'_policy_'+n: val for n, val in requests[key].items()})
    first = d.seal(out/'requests.npz', saved)
    bank_meta = check(bank, intent.BANK)
    reply = {'A': _npz(bank/'measurements.npz', bank_meta['measurements'], ('counts',))['counts'],
             'C': load(parents['C'], m.RECEIPTS['C'], 'replies')['counts']}
    second = d.seal(out/'replies.npz', reply)
    results, verdicts = {}, {}
    for key in ('A', 'C'):
        truth = load(parents[key], m.RECEIPTS[key], 'private', ('truth',))['truth']
        group = np.arange(len(truth))//(28 if key == 'A' else 30)
        res, v = assessment(historical[key], requests[key], reply[key] > 0, truth, group)
        require(res['original']['fixed'] == (26 if key == 'A' else 32), 'prior controls')
        results[key] = res
        verdicts.update({key+'_'+k: x for k, x in v.items()})
    dump(out/'done.json', dict(parents=m.RECEIPTS, bank=intent.BANK, requests=first, replies=second,
                               private=d.seal(out/'private.npz', verdicts),
                               summary=dump(out/'summary.json', dict(replay=checks, policy=results))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
