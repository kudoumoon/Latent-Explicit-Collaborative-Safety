"""C15-D2. Score frozen source rankings and offline same-role contrasts."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C9_motion.metrics import LENGTH, TOL
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C13_applicability import scoring as s
from experiments.E4_67C14_relations import outcomes, surface_age, targets, transport
from . import role as model


def read(fit, pin, old, bridge):
    meta = check(fit, pin)
    require((meta['field'], meta['motion'], meta['train']) == (model.FIELD, model.MOVE, transport.A)
            and meta['modes'] == list(model.MODES) and meta['heads'] == list(model.HEADS)
            and meta['ridge'] == model.RIDGE and digest(fit/'weights.npz') == meta['weights'],
            'D1 provenance')
    data = _npz(fit/'scores.npz', meta['data'], ('ids', 'actions', 'rank'))
    info = check(old, outcomes.G1)
    plans = _npz(old/'selected.npz', info['selected'], info['methods'])
    roster = _npz(bridge/'roster.npz', check(bridge, s.D3)['roster'],
                  ('actions', 'scenes', 'groups', 'donors'))
    outcomes.align(data, plans, roster)
    r = data['rank']
    require(r.shape == (len(model.MODES), len(model.HEADS), 90, 34, 144)
            and r.dtype == np.float64 and np.isfinite(r).all(), 'D1 ranking schema')
    scores = {head+'_'+mode: r[i, j] for i, mode in enumerate(model.MODES)
              for j, head in enumerate(model.HEADS)}
    return data['ids'], scores, roster


def pairs(gap, role, proof, length, eligible):
    """All oriented equal-length contrasts, including unavailable source sets."""
    cross = gap < -.001
    member = role[:, None, :] == np.arange(2)[:, None]
    direct = (member[:, :, None, :] & proof[:, None]).any(-1)
    require(not (direct & ~cross).any() and np.array_equal(proof.any(-1), direct.any(1)),
            'same-role implication')
    use = eligible & (length > 0)
    same = length[:, :, None] == length[:, None, :]
    pos = cross & use[:, None]
    neg = ~cross & use[:, None]
    h, r, a, b = np.nonzero(pos[..., None] & neg[:, :, None, :] & same[:, None])
    present = member[h, r].any(-1)
    cert = direct[h, r, a]
    require(not direct[h, r, b].any(), 'proof on non-penetrating comparison')
    strata = dict(no_proxy=~present, partial=present & ~cert, direct=cert)
    require((sum(strata.values()) == 1).all(), 'source partition')
    return np.column_stack((h, r, a, b)), strata


def split_partial(rows, partial, x, grid, proof, label):
    h, r, a, b = rows.T
    other = x['gap'][h, 1-r, b] < -.001
    kind = x['kinds'][h, 1-r]
    rigid, disc = other & (kind == 1), other & (kind == 2)
    require(np.array_equal(other, rigid | disc), 'unknown competing actor')
    neither = ~proof[h, a].any(-1) & ~proof[h, b].any(-1)
    miss = ~grid[r, h, a]
    absent = ~grid[:, h, a].any(0) & ~grid[:, h, b].any(0)
    require(not (absent & ~neither).any(), 'inconsistent grid certificate')
    isolated = ((label[h, a] == 'BLOCK') & (label[h, b] == 'FREE')
                & (x['gap'][h, 1-r, a] >= -.001) & ~other)
    return {k: partial & v for k, v in dict(
        primary=r == 0, secondary=r == 1, isolated=isolated,
        negative_other_rigid=rigid, negative_other_disc=disc, negative_no_crossing=~other,
        full_grid_missing=miss, grid_only=~miss, neither_proved=neither,
        full_grid_neither_proved=absent).items()}


def hierarchy(values, history, unit, scene):
    """Equal weight within history, then parent, then scene. Empty stays empty."""
    m = dict(n=len(history), histories=len(np.unique(history)),
             groups=len(np.unique(unit[history]//3)), scenes=0, macro=None, leave=None)
    if len(history):
        keys, v = s.by_scene([values], unit[history], scene)
        m.update(scenes=len(keys), macro=float(v.mean()))
        if len(keys) > 1:
            z = s.leave(v[:, 0])
            m['leave'] = [float(z.min()), float(z.max())]
    return m


def compare(flags, h, unit, scene, ties=None):
    """Summarize every head and mode on identical rows, retaining paired flips."""
    reports = {}
    for key, hit in flags.items():
        row = hierarchy(hit.astype(float), h, unit, scene)
        row['hits'] = int(hit.sum())
        if ties is not None:
            row['ties'] = int(ties[key].sum())
            row['wrong'] = len(h)-row['hits']-row['ties']
        reports[key] = row
    for head in model.HEADS:
        key = head+'_H'
        hit = flags[key]
        refs = [head+'_'+mode for mode in model.MODES if mode != 'H']
        if head == 'role':
            refs.append('proof_H')
        delta = {}
        for ref in refs:
            other = flags[ref]
            v = hierarchy(hit.astype(float)-other, h, unit, scene)
            delta[ref] = dict(gain=int((hit & ~other).sum()), loss=int((other & ~hit).sum()),
                              macro=v['macro'], leave=v['leave'])
        reports[key]['vs'] = delta
    return reports


def margins(rows, role, scores, oracle):
    """Oracle restricts *both* actions to exactly the same true proxy set."""
    h, r, a, b = rows.T
    mask = role[h] == r[:, None]
    if oracle:
        require(mask.any(1).all(), 'empty oracle proxy')
    diff = {}
    for k, z in scores.items():
        if oracle:
            d = ((z[h, a]-z[h, b])*mask).sum(1)/mask.sum(1)
        else:
            d = z[h, a].max(1)-z[h, b].max(1)
        require(np.isfinite(d).all(), 'invalid response')
        diff[k] = d
    return diff


def contrasts(scores, rows, strata, role, unit, scene):
    result, raw = {}, {}
    h, r, a, b = rows.T
    for key, z in scores.items():
        best = z.argmax(-1)
        raw['top_a__'+key] = role[h, best[h, a]] == r
        raw['top_b__'+key] = role[h, best[h, b]] == r
    for name, oracle in [('all_max', False), ('oracle_mean', True)]:
        available = ~strata['no_proxy'] if oracle else np.ones(len(rows), bool)
        selected = rows[available]
        d = margins(selected, role, scores, oracle)
        raw[name+'_index'] = np.flatnonzero(available)
        raw.update({name+'__'+k: v for k, v in d.items()})
        panels = {}
        for key, mask in strata.items():
            if oracle and key == 'no_proxy':
                continue
            m = mask[available]
            wins = {k: v[m] > TOL for k, v in d.items()}
            ties = {k: abs(v[m]) <= TOL for k, v in d.items()}
            panels[key] = compare(wins, selected[m, 0], unit, scene, ties)
            if not oracle:
                for mode, row in panels[key].items():
                    top_a, top_b = (raw[p+mode][m] for p in ('top_a__', 'top_b__'))
                    row.update(top_a=int(top_a.sum()), top_b=int(top_b.sum()),
                               win_top_a=int((wins[mode] & top_a).sum()))
                    row['ownership'] = hierarchy(top_a.astype(float), h[m], unit, scene)
        result[name] = panels
    return result, raw


def location(scores, proxy, proof, block, unit, scene):
    """Same slate and fixed budgets for all modes. Zero rank denotes no evidence."""
    seen, cert = proxy.any(-1), proof.any(-1)
    masks = dict(BLOCK=block, no_proxy=block & ~seen, partial=block & seen & ~cert,
                 direct=block & cert)
    require(not (proof & ~proxy).any()
            and np.array_equal(sum(masks[k] for k in ('no_proxy', 'partial', 'direct')), block),
            'location partition')
    raw, results = {}, {}
    for kind, truth in [('source', proxy), ('proof', proof)]:
        first = {k: outcomes.first_hit(z, truth) for k, z in scores.items()}
        require(all(np.array_equal(v > 0, truth.any(-1)) for v in first.values()), 'slate ceiling')
        raw.update({kind+'__'+k: v for k, v in first.items()})
        table = {}
        for name in (('BLOCK', 'partial', 'direct') if kind == 'source' else ('BLOCK', 'direct')):
            mask = masks[name]
            table[name] = {}
            for budget in (1, 4, 12):
                flags = {k: (v[mask] > 0) & (v[mask] <= budget) for k, v in first.items()}
                table[name][str(budget)] = compare(flags, np.nonzero(mask)[0], unit, scene)
        results[kind] = table
    return results, raw, masks


def main(out, fit, pin, target, table, clock, old, bridge):
    ids, scores, roster = read(fit, pin, old, bridge)
    x = _npz(target/'dev.npz', check(target, transport.A)['dev']['data'], targets.FIELDS)
    grid, proof = outcomes.proof_masks(x['proof'], x['role'], ids)
    role = np.take_along_axis(x['role'], ids, 1)
    require(np.take_along_axis(x['valid'], ids, 1).all(), 'C14-A support')
    gap = x['gap']
    proxy = model.supervision(role, gap, proof)[..., 0].transpose(0, 2, 1)
    data = surface_age.cohort(table, clock)
    g = roster['groups']
    require(np.array_equal(np.sort(g.ravel()), np.arange(90))
            and (data['group'][g] == data['group'][g[:, :1]]).all()
            and np.array_equal(data['scene'][:, None] == data['scene'],
                               roster['scenes'][:, None] == roster['scenes']), 'scene register')
    unit = np.empty(90, int)
    unit[g] = np.arange(90).reshape(30, 3)
    scene = roster['scenes'][g[:, 0]]
    label = data['label']
    block = label == 'BLOCK'
    length = np.empty(label.shape, int)
    length.flat[data['ix']] = np.broadcast_to(LENGTH, data['ix'].shape)
    require(np.array_equal(length == 0, label == 'STOP')
            and (block.sum(), (block & grid.any(0)).sum(), (block & proof.any(-1)).sum())
            == (228, 130, 91), 'C14 development panel')
    rows, strata = pairs(gap, role, proof, length, np.isin(label, ('BLOCK', 'FREE', 'CONTACT')))
    strata.update(split_partial(rows, strata['partial'], x, grid, proof, label))
    order, margins_raw = contrasts(scores, rows, strata, role, unit, scene)
    locate, first, masks = location(scores, proxy, proof, block, unit, scene)
    cross = gap < -.001
    grid_member = np.stack([(x['role'] == j).any(1) for j in (0, 1)], 1)
    grid_source = (cross & grid_member[..., None]).any(1)
    grid_cert = grid.any(0)
    require(not ((proxy.any(-1) & ~grid_source) | (grid_cert & ~grid_source)).any(),
            'source grid ceiling')
    masks.update(grid_no_proxy=block & ~grid_source, grid_partial=block & grid_source & ~grid_cert,
                 grid_direct=block & grid_cert, partial_grid_missing=masks['partial'] & ~grid_cert)
    masks.update(disc_only=block & (cross & (x['kinds'] == 2)[..., None]).any(1)
                 & ~(cross & (x['kinds'] == 1)[..., None]).any(1),
                 no_crossing=block & ~cross.any(1), multiple=block & cross.all(1))
    for j, name in enumerate(('primary', 'secondary')):
        actor = block & cross[:, j]
        known = (role == j).any(1)[:, None]
        direct = (proof & (role[:, None] == j)).any(2)
        masks.update({name+'_direct': actor & direct, name+'_partial': actor & known & ~direct,
                      name+'_no_proxy': actor & ~known})
    coverage = {k: targets.scope(v, unit//3, scene[unit//3]) for k, v in masks.items()}
    summary = dict(coverage=coverage, pairs_total=len(rows), order=order, location=locate)
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, ids=ids, rows=rows, role=role, gap=gap, proof=proof, grid=grid,
                            proxy=proxy, label=label, unit=unit, scene=scene, length=length,
                            kinds=x['kinds'], grid_member=grid_member, **first, **margins_raw,
                            **{'pair__'+k: v for k, v in strata.items()},
                            **{'scope__'+k: v for k, v in masks.items()})
    dump(out/'done.json', dict(fit=pin, target=transport.A, table=s.EVAL, clock=s.CLOCK,
                               old=outcomes.G1, bridge=s.D3, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    out, fit, pin, *paths = sys.argv[1:]
    main(Path(out), Path(fit), pin, *map(Path, paths))
