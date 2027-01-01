"""M57. OUT DATA M47 BANK M55 TRANSFER DENSITY OWNER.
Only pre-existing history. A withdrawn warning does not certify safe motion.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from . import support_ceiling as sc, address_effect as ae
from .leverage import check, digest, load, seal, OWNER, SEEDS
from .signature_targets import save

ADDRESS = '0bb53f4231778cf5ba3820130defc16467a51537b29d49d610a2730b2e8ac1c3'
MODES = ('base', 'joint', 'clock', 'front', 'alternative', 'static', 'six', 'twelve', 'floor')
LAGS = (0, 6, 12, 24)


def times(start, end):
    return np.array([t for t in range(start+1, end) if t*2 != start+end])


def history(point, offset):
    xyz = point.astype(float)
    path = np.concatenate([xyz[None], xyz[None]+offset[::-1].astype(float)])
    lag = np.array(LAGS, float)[:, None, None]
    return np.stack([path, np.broadcast_to(xyz, path.shape), xyz+lag*offset[2]/6.,
                     xyz+lag*offset[1]/12.])


def observation(point, k, depth):
    near, unknown = ae.ct.ch.alt.check_middle(point, k, depth)
    return np.where(near, 1, np.where(unknown, 0, -1)).astype(np.int8)


def measure(paths, k, depth):
    replies = [[], []]
    for t, (x, y) in enumerate(zip(LAGS, LAGS[1:])):
        lags = times(x, y)
        for lag, other in zip(lags, lags[::-1]):
            q = (lag-x)/(y-x)
            loc = (1.-q)*paths[:, t]+q*paths[:, t+1]
            for data, when in zip(replies, (lag, other)):
                data.append(observation(loc.reshape(-1, 3), k, depth[48-when]).reshape(loc.shape[:2]))
    return np.array(replies).transpose(0, 2, 3, 1)


def outcomes(paths, commands):
    basis = ae.ct.ch.sh.motion_basis(commands)
    frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    future = 2*paths[0, 0]-paths
    return np.stack([[ae.tr._penetrates(v[t], v[t+1], t, frame, commands@basis)
                      for t in range(3)] for v in future])


def votes(replies):
    """Only an observed contradiction and an observed near return can win."""
    old, alt = replies[0], replies[1:]
    win = ((old == -1) & (alt == 1)).any(-1)
    loss = ((old == 1) & (alt == -1)).any(-1)
    return win & ~loss


def resolve(better, hazard):
    check(better.shape == hazard.shape and better.dtype == hazard.dtype == bool, 'contest')
    return better.any(0) & ~(better & hazard).any(0)


def challenge(reply, hit):
    """Input per site, shared measurements repeated by action. Return withdrawn rows."""
    parts, other = hit[0], hit[1:].any(1)
    valid = parts.any(0)
    result = {name: valid.copy() for name in MODES}
    result['base'][:] = False
    result['alternative'] &= ~other.any(0)
    result['floor'][:] = True
    begin = 0
    for t, (x, y) in enumerate(zip(LAGS, LAGS[1:])):
        end = begin+len(times(x, y))
        segment = reply[..., begin:end]
        better = votes(segment[0])
        keep = ~parts[t]
        result['joint'] &= keep | resolve(better, other)
        result['clock'] &= keep | resolve(votes(segment[1]), other)
        result['front'] &= keep | (segment[0, 0] == -1).any(-1)
        for j, key in enumerate(('static', 'six', 'twelve')):
            result[key] &= keep | (better[j] & ~other[j])
        begin = end
    check(begin == reply.shape[-1], 'clock')
    return np.stack([result[k] for k in MODES])


def retained(z):
    ids = z['ids']
    original = np.unpackbits(z['original'], axis=-1, count=1560).astype(bool)
    h, a, p, t = z['rows'].T
    key = np.searchsorted(ids, h), a, p
    check(original[key].all() and (t == 2).all() and np.array_equal(ids[key[0]], h), 'address')
    updated = original.copy()
    updated[key] = z['support'][np.arange(len(a)), z['post_codes']]
    protected = np.zeros_like(updated)
    protected[key] = True
    return original, updated, protected


def bank(view, public, ids, motion, bits):
    rows, sites, ids_by_pair, effects, replies = [], [], [], [], []
    for i, name in enumerate(ids):
        a, p = np.where(bits[i])
        if not len(p):
            continue
        loc, ix = np.unique(p, return_inverse=True)
        path = history(view.point[i, loc], motion[i][:, loc])
        depth = public['z'][name].astype(float)
        k = public['k'][name].astype(float)
        reply = measure(path, k, depth)
        check(reply.shape == (2, 4, len(loc), 18), 'reply shape')
        reach = outcomes(path, view.action[i])
        rows.append(np.column_stack((np.full(len(a), i), a, p)))
        ids_by_pair.append(ix+sum(len(x) for x in sites))
        sites.append(np.column_stack((np.full(len(loc), i), loc)))
        effects.append(reach[:, :, a, ix])
        replies.append(reply)
    return dict(pairs=np.concatenate(rows), sites=np.concatenate(sites),
                back=np.concatenate(ids_by_pair), segments=np.concatenate(effects, 2),
                replies=np.concatenate(replies, 2))


def read(bits, ctx):
    return ae.ct.sc.cs.estimate([bits]*len(SEEDS), ctx['source'], ctx['law'], ctx['fixed'], ctx['face'])


def emit(out, data, old, cache, parent, ref, density):
    ids, public = ae.ct.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    view = ae.ct.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    check(all(np.array_equal(z['ids'], ids) for z in [old, parent, cache])
          and np.array_equal(view.action, parent['action']), 'identity')
    h, f = cache['index'].T
    use = cache['fold'][h] == f
    check(np.array_equal(h[use], np.arange(len(ids))) and
          np.array_equal(old['fold'], parent['fold']) and
          np.array_equal(old['fold'], cache['fold']), 'fold identity')
    motion = cache['hy_offset'][use].astype(float)
    ctx = ae.ct.sc.sw.context(out, ref, density, old)
    original, kept, protected = retained(old)
    for name, bits in [('pre', original), ('post', kept)]:
        risk, alarm = read(bits, ctx)
        check(np.array_equal(alarm, old[name]) and np.array_equal(risk, old[name+'_risk']),
              'frozen M46 '+name)
    extra = parent['hy_anchor'] & ~old['pre']
    base = old['post'] | extra
    check(np.array_equal(base, parent['hy_anchor_scope']), 'M55')
    arrays = bank(view, public, ids, motion, kept & ~protected)
    pairs, lookup = arrays['pairs'], arrays['back']
    check(np.array_equal(arrays['sites'][lookup], pairs[:, [0, 2]]), 'query map')
    reply = arrays['replies'][:, :, lookup]
    withdrawals = challenge(reply, arrays['segments'])
    arrays.update(ids=ids, action=view.action, extra=extra, face=ctx['face'], fixed=ctx['fixed'],
                  original=original.sum(2), retained=kept.sum(2), protected=(kept & protected).sum(2),
                  withdrawals=withdrawals, post=old['post'])
    for mode, remove in zip(MODES, withdrawals, strict=True):
        candidate = kept.copy()
        candidate[tuple(pairs[remove].T)] = False
        risk, alarm = read(candidate, ctx)
        arrays[mode+'_risk'] = risk
        arrays[mode] = alarm | extra
        check((arrays[mode] <= base).all() and not (arrays[mode] & ~base).any(), 'only withdrawals')
    check(np.array_equal(arrays['base'], base) and
          all((arrays['floor'] <= arrays[m]).all() for m in MODES), 'limits')
    return arrays


def adjudicate(arrays, owner):
    ids = arrays['ids']
    y, contact, linked = (owner[k] for k in ('y', 'contact', 'linked'))
    check(np.array_equal(owner['ids'], ids), 'ownership')
    base = arrays['base']
    fields = ('original', 'retained', 'protected', 'face', 'extra', 'floor')
    cases = []
    for h in np.flatnonzero(base[:, 0] & ~y[:, 0]):
        cases.append([int(ids[h]), int(contact[h, 0]), *(int(arrays[k][h, 0]) for k in fields),
                      float(arrays['fixed'][h, 0]),
                      [k for k in MODES if not arrays[k][h, 0]]])
    panels = {}
    for mode, removal in zip(MODES, arrays['withdrawals'], strict=True):
        alert = arrays[mode]
        rows = {}
        for group, pop in [('all', ids >= 0), ('f3', ids < 39), ('linked_extra', (ids >= 39) & linked),
                           ('remote', ~linked)]:
            for sub, sel in [('all', np.arange(34) >= 0), ('original', np.arange(34) == 0),
                             ('extra', np.arange(34) > 0)]:
                mask = pop[:, None] & sel
                rows[group+'_'+sub] = dict(total=sc.counts(mask, y, contact),
                                            alerts=sc.counts(mask & alert, y, contact),
                                            removed=sc.counts(mask & base & ~alert, y, contact))
        h, a = np.where(base & ~alert)
        changes = np.column_stack([ids[h], a, y[h, a], contact[h, a], owner['component'][h]]).tolist()
        panels[mode] = dict(rows=rows, changes=changes, sites=int(removal.sum()),
                            actions=len(np.unique(arrays['pairs'][removal, :2], axis=0)))
    target = np.flatnonzero((arrays['pairs'] == [np.searchsorted(ids, 13), 0, 806]).all(1))
    info = dict(mutable=int(len(target)), before=int(arrays['original'][13, 0]),
                after=int(arrays['retained'][13, 0]), protected=int(arrays['protected'][13, 0]),
                alarms=[k for k in MODES if arrays[k][13, 0]])
    response = arrays['replies']
    return dict(panels=panels, original_errors=cases, case13=info,
                site_count=len(arrays['sites']), pair_count=len(arrays['pairs']),
                unassigned=int((~arrays['segments'][0].any(0)).sum()),
                reply_counts=[np.bincount((r.ravel()+1), minlength=3).tolist() for r in response],
                shared=int((response[0] == response[1]).sum()), replies=int(response[0].size))


def main(out, data, address, bank_dir, m55, transfer, density, owner):
    torch.set_num_threads(3)
    with (load(out, address, ADDRESS) as old, load(out, bank_dir, sc.gf.BANK) as cache,
          load(out, m55, sc.PIN) as parent, load(out, transfer, ae.ct.PINS['fit']) as t):
        arrays = emit(out, data, old, cache, parent, t, density)
    files = {'predictions.npz': save(out, 'predictions.npz', **arrays)}
    with load(out, owner, OWNER) as o:
        result = adjudicate(arrays, o)
    seal(out, files=files, script=digest(Path(__file__)), address=ADDRESS, bank=sc.gf.BANK,
         m55=sc.PIN, transfer=ae.ct.PINS['fit'], density=ae.ct.al.transfer.PINS['density'],
         owner=OWNER, methods=MODES, **result, scope='Development warning replay only. '
         'Cases: id contact pre_n post_n locked_n face extra floor fixed withdrawn_by. '
         'Changes: id action dangerous contact component. Risk excludes frozen supplement.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
