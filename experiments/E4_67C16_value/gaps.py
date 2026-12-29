"""C16-A. Reconcile candidate-level silence, physical witnesses and query reach."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import action_order, verified_bank
from experiments.E4_67C9_motion.metrics import ANGLE, LENGTH
from experiments.E4_67C11_value import panels
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.ray_extract import _canonical, _checked, _npz
from experiments.E4_67C11_value.replay import receipt
from experiments.E4_67C14_relations import overlap, transport
from experiments.E4_67C15_sources import arrival, memory, role

PINS = dict(
    read3='d9ec8afab871fdd2a44b4ece5aa42076f1042fcc73b43706200bd30d6e15aa18',
    query2='44a74db6bc6c1c44135f1ade10ae248623694eab2084a9f49108634c7b800cbc',
    budget2='e2400d0f921721defbd7b859f15d78b103dd55cc49c4da86b73793dca2ebd1f9',
    rolescore1='25c1c0f422df17e6403aafc9c5784284b6f5dd488e52256c4bcc016a65b88bab',
    arrival2='2f9b5ea56a6b3a0860c44e0ec66ddeefe3580c158462774f4d80d784472899e3',
    bind2='4180af98e0bc7d12acb683bce10e37893f4a12d7011e2d5ccbdac388a4958f94',
    outcomes1=memory.D2, prep1=panels.PINS['prep1'], audit1=panels.AUDIT,
    index1='1bfad50678eb5ad10abe9c71ab67fe66a3bfe76ca2c1ee7e9accf423a2bef3ef',
    target1=transport.A,
    extent1='29e6b4b0315c7940c350cf19d32e2b20fe8428392adc078367a5a3181f3eee20')
# Original aligned inputs first. Add fitted mean-only models, then mismatch controls.
BASE = ('G', 'base', 'old_geo', 'X', 'old_H', 'H', 'Z', 'rgb')
ALIGNED = (*BASE, 'X_U', 'H_U', 'Z_U', 'rgb_U')
FITS = (*ALIGNED, 'shift', 'shuffle', 'shift_U', 'shuffle_U')
ALL = (*FITS, *(k+'_cut' for k in ('H', 'X', 'Z', 'rgb', 'shift', 'shuffle')),
       *(f'{k}_rotate{i}' for k in ('H', 'X') for i in range(1, 12)))
FAMILIES = dict(H_only=('H',), geometry=BASE[:4], H=BASE[4:6], Z=('Z',), rgb=('rgb',),
                geometry_U=(*BASE[:4], 'X_U'), H_U=(*BASE[4:6], 'H_U'),
                Z_U=('Z', 'Z_U'), rgb_U=('rgb', 'rgb_U'),
                core=('X', 'H', 'Z', 'rgb'), base8=BASE, aligned12=ALIGNED,
                fitted16=FITS, all44=ALL)
LABELS = ('BLOCK', 'FREE', 'CONTACT', 'navigation', 'STOP')
V3 = ('REJECT', 'UNKNOWN', 'PASS', 'NA')
PHYSICAL = ('PENETRATION', 'CONTACT', 'FREE', 'UNOBSERVED')
PC = 'add_part_H'


def counts(values, categories, mask):
    out = {k: int((values[mask] == k).sum()) for k in categories}
    require(sum(out.values()) == int(mask.sum()), 'unaccounted category')
    return out


def validate_v3(decisions, physical, absent):
    """Check the observed equality without using witness absence to assign a decision."""
    require(np.isin(decisions, V3).all() and np.isin(physical, PHYSICAL).all()
            and np.array_equal(decisions == 'REJECT', physical == 'PENETRATION')
            and np.array_equal(physical == 'PENETRATION', ~absent), 'C11/C13 witness')


def frozen(audit, mapping, a, o):
    rows = {(r['trial'], r['idx']): r for r in receipt(audit)}
    require(len(rows) == 8402, 'C11 census')
    base, native, served = [], [], []
    for i, act in enumerate(a['actions']):
        entry = mapping[f'{231+i:03d}']
        order, uid = entry['order'], a['group'][i]
        require(entry['split'] == 'dev' and sorted(order) == list(range(34)), 'C9 permutation')
        _canonical(act)
        verified_bank(uid, act[np.argsort(order)])
        native.append(np.asarray(action_order(uid))[order])
        served.append(order)
        row = [rows[entry['trial'], j] for j in order]
        require(all(m['group'] == uid and m['scene'] == a['scene'][i] for m in row),
                'C11 history')
        base.append(row)

    def field(k):
        return np.asarray([[r[k] for r in row] for row in base])

    native = np.asarray(native)
    label = np.where(field('protocol') == 'counterfactual_stop', 'STOP', np.where(
        field('protocol') == 'counterfactual_static', 'navigation', field('y')))
    ix = o['ix']
    require(np.array_equal(np.sort(ix.ravel()), np.arange(3060))
            and (native.ravel()[ix] == np.arange(34)).all()
            and np.array_equal(label, a['label']) and np.array_equal(field('y'), a['status'])
            and np.array_equal(a['status'].ravel()[ix], np.array(['FREE', 'BLOCK', 'CONTACT'])[o['y']])
            and np.array_equal(a['gate'].ravel()[ix], o['gate'])
            and np.array_equal(label == 'STOP', ~a['actions'].any(-1)), 'actions or labels')
    physical = np.asarray([['UNOBSERVED' if r['physical'] is None else r['physical']
                            for r in row] for row in base])
    validate_v3(field('v3'), physical, a['absent'])
    group = o['unit'][:, 0]//3
    scene = o['scene'][group]
    require(np.array_equal(overlap.partition(group), overlap.partition(a['group']))
            and np.array_equal(overlap.partition(scene), overlap.partition(a['scene'])),
            'C11 group or scene')
    return dict(label=label, group=group, scene=scene, actions=a['actions'],
                native=native, served=np.asarray(served), v3=field('v3'), physical=physical,
                required=field('required').astype(int), missing=field('missing').astype(int),
                reason=field('reason').astype(str), witness=~a['absent'])


def read_logits(paths, meta, ids, actions):
    cd = meta['read3']
    require(cd['fit'] == PINS['bind2'] and cd['d2'] == PINS['outcomes1'], 'score ancestry')
    raw = overlap.private(paths['read3'], cd, ['logit__'+k for k in ALL])
    z = {k: raw['logit__'+k] for k in ALL}
    fm, folder = meta['bind2'], paths['bind2']
    aligned = _npz(folder/'alignment.npz', fm['align'], ('ids', 'actions', 'r', 'mu', 'sd'))
    require(np.array_equal(ids, aligned['ids']) and np.array_equal(actions, aligned['actions']),
            'binding alignment')
    source = overlap.private(paths['outcomes1'], meta['outcomes1'],
                             ['logit__'+k for k in ('G', 'H', 'geo', 'base')])
    replay = dict(G=source['logit__G'], old_H=source['logit__H'], old_geo=source['logit__geo'])
    for key, record in fm['runs'].items():
        path = folder/(key+'.npz')
        require(digest(path) == record['sha'], 'fit '+key)
        with np.load(path, allow_pickle=False) as f:
            replay.update({k: f[k] for k in record['fields']})
    require(set(replay) == set(ALL) and len(ALL) == 44
            and all(v.shape == (90, 34) and np.isfinite(v).all()
                    and np.array_equal(v, replay[k]) for k, v in z.items())
            and np.max(abs(source['logit__base']-z['base'])) <= 1.e-10, 'C15 logit replay')
    return z


def queries(ids, full, plans, recorded):
    require(ids.dtype.kind in 'iu' and (ids >= 0).all() and (ids < full.shape[-1]).all()
            and (np.diff(np.sort(ids, axis=-1)) > 0).all(), 'slate identity')
    result = {}
    for k, q in plans.items():
        require(q.dtype.kind in 'iu' and q.shape == (*full.shape[:2], 4)
                and (np.diff(np.sort(q, axis=-1), axis=-1) > 0).all()
                and (q[..., None] == ids[:, None, None, :]).any(-1).all(), 'query addresses '+k)
        hit = np.take_along_axis(full, q, axis=2)
        require(np.array_equal(hit, recorded[k]), 'query proof '+k)
        result[k] = hit.any(-1)
    return result


def matched_pairs(pairs, labels, group):
    require(pairs.ndim == 2 and pairs.shape[1] == 2 and pairs.dtype.kind in 'iu'
            and (pairs >= 0).all() and (pairs < labels.size).all(), 'matched index')
    left, right = pairs.T
    n = labels.shape[-1]
    require((left % n == right % n).all() and (left//n != right//n).all()
            and (group[left//n] == group[right//n]).all()
            and (labels.ravel()[pairs] == ['BLOCK', 'FREE']).all(), 'matched pair')
    matched = np.zeros_like(labels, bool)
    matched.flat[left] = True
    return matched


def support(paths, meta, a, o, full, bank, z):
    def read(key, fields):
        return overlap.private(paths[key], meta[key], fields)

    ids = o['ids']
    qm = meta['query2']
    require(qm['fit'] == PINS['bind2'] and qm['model'] == meta['rolescore1']['fit']
            and meta['budget2']['query'] == PINS['query2']
            and meta['arrival2']['shape'] == PINS['extent1']
            and meta['arrival2']['budget'] == PINS['budget2']
            and meta['arrival2']['score'] == PINS['read3'], 'query ancestry')
    plans = _npz(paths['query2']/'addresses.npz', qm['addresses'], ['ids', 'alarm', *qm['methods']])
    g = read('budget2', ['alarm', 'scene', 'unit', *qm['methods']])
    require(np.array_equal(plans.pop('ids'), ids) and np.array_equal(plans.pop('alarm'), g['alarm'])
            and np.array_equal(g['alarm'], z['H'] >= 0)
            and all(np.array_equal(g[k], o[k]) for k in ('unit', 'scene')), 'C15-G ordering')
    hits = queries(ids, full, plans, g)
    role_ids = np.take_along_axis(a['role'], ids, axis=1)
    gap = a['gap'].min(-1)
    proxy = role.supervision(role_ids, gap, o['proof'])[..., 0].transpose(0, 2, 1)
    d = read('rolescore1', ['ids', 'label', 'proof', 'role', 'proxy', 'grid', 'gap', 'kinds'])
    require(all(np.array_equal(d[k], x) for k, x in dict(
        ids=ids, label=a['label'], proof=o['proof'], role=role_ids, proxy=proxy,
        grid=o['roles'], kinds=a['kinds']).items())
        and np.allclose(gap, d['gap'], atol=1.e-12, rtol=0), 'C15-D supervision')
    i = read('arrival2', ['old', 'current', 'moving', 'tested', 'rigid', 'block', 'absent',
                          *arrival.QUERIES, *arrival.MODELS])
    block = a['label'] == 'BLOCK'
    cross = gap < -.001
    rigid = (cross & (a['kinds'] == 1)[..., None]).transpose(1, 0, 2)
    current = np.unpackbits(a['proof'][..., full.shape[-1]//8:], axis=-1).astype(bool)
    final_roles = a['role'][:, full.shape[-1]:]
    final = np.stack([(current & (final_roles[:, None] == j)).any(-1) for j in (0, 1)])
    require(np.array_equal(i['old'], o['roles']) and np.array_equal(final, i['current'])
            and np.array_equal(final.any(0), current.any(-1)) and np.array_equal(i['rigid'], rigid)
            and np.array_equal(i['block'], block) and np.array_equal(i['absent'], block & a['absent'])
            and not (i['moving'].any(0) & ~i['tested']).any()
            and not ((i['old'] | final | i['moving']) & ~rigid).any()
            and all(np.array_equal(z[k] >= 0, i[k]) for k in arrival.MODELS)
            and all(np.array_equal(hits[k], i[k]) for k in arrival.QUERIES), 'C15-I replay')

    def relevant(roles):
        member = np.stack([(roles == j).any(1) for j in (0, 1)], 1)
        return (member[..., None] & cross).any(1)

    grid = full.any(-1)
    patch = (full & bank['patch_valid'][:, None]).any(-1)
    view = (full & bank['in_view'][:, None]).any(-1)
    positive = (full & bank['has_score'][:, None]).any(-1)
    require(not ((positive & ~patch) | (patch & ~view)).any(), 'patch support')
    alternate = {k: np.take_along_axis(full, bank['plan__'+k][:, None], axis=2).any(-1)
                 for k in ('index_geo', 'index_H_1051', 'index_H_2027')}
    raw = dict(ids=ids, proof=o['proof'], proxy=proxy, role=role_ids, gap=gap, kinds=a['kinds'],
               old=i['old'], current=final, moving=i['moving'], rigid=rigid, tested=i['tested'],
               grid_proxy=relevant(a['role'][:, :full.shape[-1]]), current_proxy=relevant(final_roles),
               no_patch=grid & ~patch, outside=grid & ~view, no_positive=grid & ~positive,
               pc_addresses=plans[PC], pc_bits=g[PC], **{'query__'+k: v for k, v in hits.items()},
               **{'alternate__'+k: v for k, v in alternate.items()})
    return raw, hits


def strata(a, hits):
    grid, current, free = (a[k].any(0) for k in ('old', 'current', 'moving'))
    slate, proxy = a['proof'].any(-1), a['proxy'].any(-1)
    pc = hits[PC]
    require(not ((pc & ~slate) | (slate & ~grid) | (slate & ~proxy)
                 | (grid & ~a['grid_proxy']) | (current & ~a['current_proxy'])).any(), 'reach')
    source = grid.astype(int)+2*current+4*free
    reach = dict(pc_hit=pc, slate_unqueried=slate & ~pc, grid_unlisted=grid & ~slate,
                 current_beyond_grid=current & ~grid, free_only=free & ~(grid | current),
                 none=source == 0)
    require((sum(reach.values()) == 1).all(), 'exclusive reach')
    rigid = a['rigid'].any(0)
    any_proxy = a['grid_proxy'] | a['current_proxy']
    flags = dict(**reach, grid=grid, current=current, free=free, tested=a['tested'],
                 primary_rigid=a['rigid'][0], secondary_rigid=a['rigid'][1],
                 untested=~a['tested'], rigid=rigid, without_rigid=~rigid,
                 none_rigid=(source == 0) & rigid, none_untested=(source == 0) & ~a['tested'],
                 slate_direct=slate, slate_partial=proxy & ~slate, slate_no_proxy=~proxy,
                 grid_partial=a['grid_proxy'] & ~grid, grid_no_proxy=~a['grid_proxy'],
                 joint_partial=any_proxy & ~(grid | current), joint_no_proxy=~any_proxy,
                 no_patch=a['no_patch'], outside=a['outside'], no_positive=a['no_positive'],
                 **{k: a['alternate__'+k] for k in ('index_geo', 'index_H_1051', 'index_H_2027')})
    return source, flags


def cohorts(block, z, hits, a, flags):
    alarm = {k: np.logical_or.reduce([z[v] >= 0 for v in names]) for k, names in FAMILIES.items()}
    raw = {k: block & ~x for k, x in alarm.items()}
    missed = raw['H_only']
    pc = hits[PC]
    matched = a['matched']
    absent = block & ~a['witness']
    selected = missed & pc
    other = matched & absent & flags['grid']
    groups = dict(BLOCK=block, absent=absent, matched=matched, matched_absent=matched & absent,
                  matched_grid=other, pc=block & pc, pc_warned=block & pc & ~missed,
                  pc_missed=selected, h_missed_elsewhere=missed & ~pc,
                  both_37=other & selected, grid=block & flags['grid'],
                  slate=block & flags['slate_direct'], no_source=block & flags['none'],
                  absent_no_source=absent & flags['none'])
    groups.update(pc_missed_absent=selected & absent, pc_missed_witness=selected & ~absent,
                  pc_missed_any44=selected & alarm['all44'])
    for key, mask in raw.items():
        groups['miss_'+key] = mask
        groups['miss_'+key+'_absent'] = mask & absent
    for key in ('all44', 'base8', 'aligned12', 'fitted16'):
        groups['miss_'+key+'_pc'] = raw[key] & selected
        groups['miss_'+key+'_no_source'] = raw[key] & flags['none']
    return groups, alarm


def panel(mask, a, flags, hits, z, alarm):
    h = mask.any(1)
    scene, group = a['scene'], a['group']
    native = a['native'][mask]
    by_scene = np.bincount(scene[np.nonzero(mask)[0]], minlength=22)
    return dict(n=int(mask.sum()), histories=int(h.sum()), groups=len(np.unique(group[h])),
                scenes=int(np.count_nonzero(by_scene)), actions=len(np.unique(native)),
                by_scene=by_scene.tolist(), by_action=np.bincount(native, minlength=34).tolist(),
                v3=counts(a['v3'], V3, mask), physical=counts(a['physical'], PHYSICAL, mask),
                witness=int(a['witness'][mask].sum()), missing=int((a['missing'][mask] > 0).sum()),
                sources={f'{i:03b}': int((a['source'][mask] == i).sum()) for i in range(8)},
                support={k: int(v[mask].sum()) for k, v in flags.items()},
                hits={k: int(v[mask].sum()) for k, v in hits.items()},
                silent={k: int((~v[mask]).sum()) for k, v in alarm.items()},
                alerts={k: int((v[mask] >= 0).sum()) for k, v in z.items()})


def main(out, *folders):
    paths = dict(zip(PINS, folders, strict=True))
    meta = {k: panels.check(paths[k], pin) for k, pin in PINS.items()}
    bank, plans, _ = memory.load_seal(paths['index1'], PINS['index1'])
    o, full = memory.truth(paths['target1'], paths['outcomes1'], bank, plans)
    o.update(overlap.private(paths['outcomes1'], meta['outcomes1'], ['y', 'gate', 'across']))
    fields = ('actions', 'label', 'status', 'gate', 'absent', 'group', 'scene',
              'proof', 'role', 'gap', 'kinds')
    shape = overlap.private(paths['extent1'], meta['extent1'], ['dev_'+k for k in fields])
    a = {k: shape['dev_'+k] for k in fields}
    require(np.array_equal(a['actions'], bank['actions'])
            and np.array_equal(a['proof'][..., :2340], np.packbits(full, axis=-1))
            and np.array_equal(a['label'] == 'BLOCK', o['mask__BLOCK'])
            and np.array_equal((a['label'] == 'BLOCK') & a['absent'], o['mask__absent']),
            'C15-A versus C14')
    mapping = json.loads(_checked(paths['prep1']/'private.json', meta['prep1']['mapping']))
    raw = frozen(paths['audit1'], mapping, a, o)
    raw['matched'] = matched_pairs(o['across'], raw['label'], raw['group'])
    require(len(o['across']) == 180 and np.array_equal(raw['matched'], o['mask__matched']),
            'C13 paired denominator')
    z = read_logits(paths, meta, o['ids'], raw['actions'])
    data, hits = support(paths, meta, a, o, full, bank, z)
    raw.update(data)
    raw['source'], flags = strata(raw, hits)
    groups, alarm = cohorts(raw['label'] == 'BLOCK', z, hits, raw, flags)
    expected = dict(BLOCK=228, matched=111, matched_absent=50, matched_grid=37, absent=86,
                    grid=130, slate=91, pc=63, pc_warned=26, pc_missed=37, miss_H_only=166,
                    absent_no_source=16)
    require(all(groups[k].sum() == n for k, n in expected.items())
            and (groups['pc_missed'] & ~raw['witness']).sum() == 17, 'archived populations')
    groups.update({k: raw['label'] == k for k in LABELS[1:]})
    summary = {k: panel(m, raw, flags, hits, z, alarm) for k, m in groups.items()}
    require([summary[k]['n'] for k in LABELS] == [228, 2719, 11, 12, 90], 'population')
    rates = json.loads(_checked(paths['read3']/'summary.json', meta['read3']['summary']))['risk']
    for name in ALL:
        require(all(summary[k]['alerts'][name] == rates[name]['absolute']['alarms'][v]
                    for k, v in zip(LABELS, ('dynamic', 'free', 'contact', 'navigation', 'stop'))),
                'reported alarms '+name)
    result = dict(families=FAMILIES, panels=summary,
                  actions=dict(angle_deg=ANGLE.tolist(), quarter_length=LENGTH.tolist()))
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **raw, **{'logit__'+k: v for k, v in z.items()},
                            **{'scope__'+k: v for k, v in groups.items()})
    dump(out/'done.json', dict(script=digest(__file__), parents=PINS,
                               private=digest(out/'private.npz'), summary=dump(out/'summary.json', result)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
