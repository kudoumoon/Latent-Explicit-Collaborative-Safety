"""C23-B. Learn which first-scan exclusions a planned second look cannot replace."""
from dataclasses import dataclass
import io
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.special import expit

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C22_segment import essential, projection, renew, retain, segment

E3 = '55edca9177501855a0e5d94b501048d9228fd2f2689647ce2bcf9b0b0b7cf533'
TAGS = ('equal', 'visible', *retain.LEARN)
ARMS = [('greedy_64', 'greedy', 64), ('E3_16', 'greedy', 16)]
ARMS += [(tag+'_16', tag, 16) for tag in TAGS]


@dataclass(frozen=True)
class Case:
    n: int                 # row in E3's index of unresolved first scans
    f: int                 # replay branch, for bookkeeping only
    r: int                 # first request
    m: int                 # row of the D3 second request for this branch
    family: int
    axis: tuple
    j: int
    columns: np.ndarray    # preplanned second angles
    cells: np.ndarray      # P, in C22 grid order
    brake: np.ndarray      # ray x mandatory braking cell
    bits: np.ndarray       # ray x predecessor
    required: np.ndarray   # E3 obligations on P
    changeable: bool
    x: dict
    visible: np.ndarray


def reverse(cells, pending):
    source = np.zeros_like(pending)
    source[cells] = True
    return projection.connect(pending, source)[cells]


def visibility(axis, first, xyz, second, q, cells):
    """Nearest angular first range as a predictor, never as a certified measurement."""
    theta = segment.b.THETA
    closest = np.abs(theta[second, None]-theta[first]).argmin(1)
    depth = np.linalg.norm(xyz[:, :2]-segment.expiry.CAMERA, axis=1)
    estimated = np.zeros(len(theta))
    estimated[second] = depth[closest]-segment.clearance.GUARD
    return reverse(cells, q & segment.b.incidence(axis).possible(estimated))


def features(history, scores, row, first, xyz, second, cells, bits, required, visible):
    i, side, j = row
    axis = history['axes'][i, side]
    length = segment.d.LENGTHS[j]
    x, y = renew.grid()[cells].T
    offsets = x[:, None]*axis+y[:, None]*np.array([-axis[1], axis[0]])-segment.expiry.CAMERA
    angle = np.arctan2(*offsets.T)
    radius = np.linalg.norm(offsets, axis=1)
    theta = segment.b.THETA
    dist = np.abs(angle[:, None]-theta[first])
    nearest = dist.argmin(1)
    depth = np.linalg.norm(xyz[nearest, :2]-segment.expiry.CAMERA, axis=1)
    gap = np.hypot(y, x-x.clip(.75*length, length))
    geo = np.column_stack([x, y, abs(y), x-length, gap, radius, dist.min(1), depth,
                           radius-depth, np.abs(angle[:, None]-theta[second]).min(1),
                           bits.sum(0), required, visible])
    result = dict(geometry=geo)
    blocks = np.arctan(((history['ids'][i, side] % 26+.5)*32-416)/segment.d.K[0, 0])
    distance = (angle[:, None]-blocks)/np.arctan(32/segment.d.K[0, 0])
    kernel = 1./(1.+distance**2)
    for tag in retain.LEARN[1:]:
        risk = np.full(len(cells), scores[tag+'_risk'][i, side, j])
        lift = kernel @ scores[tag+'_tile'][i, side, :, j] / kernel.sum(1)
        focus = kernel[:, scores[tag+'_rank'][i, side, j]]
        result[tag] = np.column_stack([geo, risk, lift, focus, geo*risk[:, None],
                                       geo*lift[:, None], geo*focus[:, None]])
    return result


def prepare(source, scored, archive):
    start = retain.read(source, 'start', ('axes', 'initial', 'grant'))
    plan = retain.subset(retain.read(source, 'requests'), 'near_two__')
    replies = retain.read(source, 'initial', [s+'_near_two__xyz' for s in retain.SCENES])
    controls = retain.read(source, 'followup', [s+'_near_renew__'+k for s in retain.SCENES
                                               for k in ('index', 'columns')])
    old = segment.replay.load(archive, E3, 'selection',
                              ('index', 'first', 'mandatory', 'greedy', 'prices', 'costs'))
    history = segment.replay.load(scored, segment.value.SCORED, 'observed', ('axes', 'ids'))
    scores = segment.replay.load(scored, segment.value.SCORED, 'requests',
                                 [tag+'_'+k for tag in retain.LEARN[1:] for k in ('risk', 'rank', 'tile')])
    require(check(archive, E3)['parent'] == retain.PIN
            and check(source, retain.PIN)['parents'][0] == segment.value.SCORED
            and np.array_equal(history['axes'], start['axes'])
            and np.array_equal(plan['rows'], np.argwhere(start['initial'] == 'UNKNOWN'))
            and plan['columns'].shape == (189, 64) and (plan['q'] == .5).all()
            and (plan['t'] == .375).all() and renew.DUE == .75 and renew.LAG == .125
            and np.array_equal(old['index'], np.argwhere(old['first'] == 'UNKNOWN')), 'D3 ledger')
    prior = retain.permitted(start, plan, replies, old, arms=ARMS[:2])
    cases = []
    for f, scene in enumerate(retain.SCENES):
        key = scene+'_near_renew__'
        ids = controls[key+'index']
        require(np.array_equal(ids, np.flatnonzero(prior['greedy_64'][f]))
                and controls[key+'columns'].shape == (len(ids), 64), 'planned requests')
        data = replies[scene+'_near_two__xyz']
        for r, (i, side, j) in enumerate(plan['rows']):
            axis = tuple(history['axes'][i, side])
            first, xyz = plan['columns'][r], data[r]
            verdict, _ = segment.verify(axis, j, .5, .375, first, xyz, plan['path'][r])
            require(verdict == old['first'][f, r], 'first verdict')
        for m, r in enumerate(ids):
            n = np.flatnonzero((old['index'] == (f, r)).all(1)).item()
            stop, price = old['costs'][n, 0], old['prices'][n]
            require(0 <= stop <= price and (stop <= 16) == prior['E3_16'][f, r], 'E3 price')
            i, side, j = plan['rows'][r]
            axis = tuple(history['axes'][i, side])
            first, xyz, second = plan['columns'][r], data[r], controls[key+'columns'][m]
            both, halt, _, p, union = essential.problem(start, plan, replies, f, r)
            brake, bits = both[:, halt[union]], both[:, p[union]]
            cells = np.flatnonzero(p)
            q = segment.necessary(j, .75, .625)
            excluded = np.zeros_like(p)
            excluded[cells] = bits.any(0)
            required, image = projection.obligations(p, q, excluded, projection.connect)
            focus = renew.c.priority(history, scores, i, side, j, xyz)['near']
            require(np.array_equal(second, renew.choose(axis, image, focus, 64)[0]), 'prepaid columns')
            visible = visibility(axis, first, xyz, second, q, cells)
            x = features(history, scores, (i, side, j), first, xyz, second, cells, bits,
                         required[cells], visible)
            cases.append(Case(n, f, r, m, i//36, axis, j, second, cells, brake, bits,
                              required[cells], bool(stop <= 16 < price), x, visible))
    require(len(cases) == 214 and len(old['index']) == 375 and sum(c.changeable for c in cases) == 63,
            'all eligible D3 cases')
    return start, plan, replies, old, cases


def requested_rows(member, indices):
    """Materialize only the requested depth rows of one archived, C-ordered NPY member."""
    require(np.lib.format.read_magic(member) == (1, 0), 'NPY version')
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
    require(not fortran and dtype == np.dtype('<f8') and shape[1:] == (64, 3), 'depth layout')
    offset, width = member.tell(), 64*3*dtype.itemsize
    require(len(set(indices)) == len(indices) and all(0 <= m < shape[0] for m in indices), 'depth keys')
    for m in indices:
        member.seek(offset + m*width)
        yield np.frombuffer(member.read(width), dtype=dtype).reshape(64, 3)


def labels(source, cases, allowed):
    """Only second ranges of the indicated families. No decisions, clocks or physical labels."""
    require(all(c.family in allowed for c in cases), 'family crossed second boundary')
    blob = _checked(source/'decisions.npz', check(source, retain.PIN)['decisions'])
    result = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for f, scene in enumerate(retain.SCENES):
            rows = [c for c in cases if c.f == f]
            with archive.open(scene+'_near_renew__xyz.npy') as member:
                scans = requested_rows(member, [c.m for c in rows])
                for c, xyz in zip(rows, scans, strict=True):
                    pending = segment.necessary(c.j, .75, .625) & segment.possible(c.axis, c.columns, xyz)
                    result[c.n] = reverse(c.cells, pending)
    require(len(result) == len(cases), 'duplicate row')
    return result


def fit(x, y, weight):
    require(np.isfinite(x).all() and y.any() and not y.all() and (weight > 0).all(), 'training')
    weight = weight/weight.sum()
    avg = weight @ x
    sd = np.sqrt(weight @ ((x-avg)**2))
    active = sd > 1.e-12
    design = np.column_stack([np.ones(len(x)), (x[:, active]-avg[active])/sd[active]])

    def objective(w):
        logit = design @ w
        slope = np.r_[0., w[1:]]
        loss = weight @ (np.logaddexp(0., logit)-y*logit) + .0005*(slope @ slope)
        return loss, design.T @ (weight*(expit(logit)-y)) + .001*slope

    model = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                     options=dict(ftol=1.e-14, gtol=1.e-9, maxiter=500))
    require(model.success and np.max(abs(model.jac)) < 1.e-6, 'logistic convergence')
    coef = np.zeros(x.shape[1])
    coef[active] = model.x[1:]/sd[active]
    return np.r_[model.x[0]-avg @ coef, coef]


def train(cases, target, held):
    train_ids = {c.n for c in cases if c.family != held}
    require(set(target) == train_ids and {c.family for c in cases} == {0, 1, 2}, 'fold membership')
    rows = [c for c in cases if c.n in train_ids and len(c.cells)]
    y = np.concatenate([target[c.n] for c in rows])
    weight = np.concatenate([np.full(len(c.cells), 1./len(c.cells)) for c in rows])
    return {tag: fit(np.vstack([c.x[tag] for c in rows]), y, weight) for tag in retain.LEARN}


def maximum_cover(brake, bits, weight, k):
    """Exactly k binary rays, hard braking constraints and weighted union of exclusions."""
    n = len(brake)
    require(bits.shape == (n, len(weight)) and np.isfinite(weight).all()
            and np.all(weight >= 0) and 0 < k <= n, 'cover shape')
    # Each distinct support needs one constraint. Its indicator can be continuous:
    # at an optimum it reaches 1 iff at least one selected binary ray covers the cell.
    mandatory = np.unique(brake.T, axis=0)
    active = weight > 0
    group, mapping = np.unique(bits[:, active].T, axis=0, return_inverse=True)
    mass = np.bincount(mapping.ravel(), weights=weight[active], minlength=len(group))
    m = len(group)
    objective = np.r_[np.zeros(n), -mass]
    fixed = np.pad(mandatory, ((0, 0), (0, m)))
    constraints = [LinearConstraint(np.r_[np.ones(n), np.zeros(m)], k, k)]
    if len(mandatory):
        constraints.append(LinearConstraint(fixed, 1., np.inf))
    if m:
        constraints.append(LinearConstraint(np.column_stack([group, -np.eye(m)]), 0., np.inf))
    sol = milp(objective, integrality=np.r_[np.ones(n), np.zeros(m)], bounds=Bounds(0., 1.),
               constraints=constraints, options={'mip_rel_gap': 0.})
    require(sol.success and sol.status == 0, 'retention optimization')
    keep = np.flatnonzero(sol.x[:n] > .5)
    score = weight @ bits[keep].any(0)
    require(len(keep) == k and brake[keep].any(0).all()
            and np.max(abs(sol.x[:n]-np.rint(sol.x[:n]))) < 1.e-6
            and abs(score + sol.fun) < 1.e-6 and abs(score + sol.mip_dual_bound) < 1.e-6,
            'uncertified retention')
    return keep


def select(c, model):
    predictions = dict(equal=np.ones(len(c.cells)), visible=c.visible.astype(float))
    for tag, w in model.items():
        predictions[tag] = expit(c.x[tag] @ w[1:]+w[0])
    choices = {}
    for tag, p in predictions.items():
        require(np.isfinite(p).all(), 'prediction')
        if c.changeable:
            choices[tag] = maximum_cover(c.brake, c.bits[:, c.required], p[c.required], 16)
    return predictions, choices


def crossfit(source, old, cases):
    selection = dict(old)
    selection.update({tag: old['greedy'].copy() for tag in TAGS})
    fitted, predictions = {}, {}
    for held in range(3):
        train_rows = [c for c in cases if c.family != held]
        target = labels(source, train_rows, set(range(3))-{held})
        model = train(cases, target, held)
        del target
        fitted[f'train_{held}'] = np.array([c.n for c in train_rows])
        fitted.update({f'{tag}_{held}': w for tag, w in model.items()})
        for c in cases:
            if c.family != held:
                continue
            predictions[c.n], choices = select(c, model)
            for tag, keep in choices.items():
                selection[tag][c.n] = essential.extend(keep, old['greedy'][c.n])
        print('held family', held, 'trained rows', len(train_rows), flush=True)
    require(len(predictions) == len(cases) and all(np.all(np.sort(selection[tag], 1) == np.arange(64))
            for tag in TAGS), 'retention identities')
    fitted.update(index=np.array([c.n for c in cases]), family=np.array([c.family for c in cases]),
                  changeable=np.array([c.changeable for c in cases]),
                  offsets=np.r_[0, np.cumsum([len(c.cells) for c in cases])],
                  cells=np.concatenate([c.cells for c in cases]),
                  required=np.concatenate([c.required for c in cases]))
    fitted.update({tag: np.concatenate([predictions[c.n][tag] for c in cases]) for tag in TAGS})
    return selection, fitted


def evaluate(source, archive, cases, fitted, selection, grants, states):
    """Only after the decision seal. Reverse verification and forward decisions must agree."""
    reference = segment.replay.load(archive, E3, 'decisions', ('greedy_16', 'greedy_64'))
    old = segment.replay.load(archive, E3, 'grants', ('greedy_16', 'greedy_64'))
    for key, name in [('greedy_16', 'E3_16'), ('greedy_64', 'greedy_64')]:
        require(np.array_equal(reference[key], states[name]) and np.array_equal(old[key], grants[name]),
                'C22-E3 anchor')
    target = labels(source, cases, set(range(3)))
    offline = dict(target=np.concatenate([target[c.n] for c in cases]))
    family = fitted['family']
    scene = np.array([c.f for c in cases])
    can_change = fitted['changeable']
    offsets = fitted['offsets']
    length = np.diff(offsets)
    nonempty = length > 0
    n = fitted['index']
    f, r = selection['index'][n].T
    for name, tag, k in ARMS:
        misses = []
        for c in cases:
            keep = selection[tag][c.n, :k]
            miss = int((target[c.n] & ~c.bits[keep].any(0)).sum())
            misses.append(miss)
            passed = states[name][c.f, c.r] == 'PASS'
            require(passed == (grants[name][c.f, c.r] and not miss), 'reverse verification')
        offline['miss_'+name] = np.array(misses)
    for tag in TAGS:
        error = (fitted[tag]-offline['target'])**2
        offline['squared_error_'+tag] = np.array([error[a:b].sum()
                                                  for a, b in zip(offsets, offsets[1:])])

    def group(mask):
        tested = mask & nonempty
        result = dict(rows=int(mask.sum()), cells=int(length[mask].sum()),
                      without_cells=int((mask & ~nonempty).sum()),
                      required=int(sum(target[c.n].sum() for c in cases if c.n in n[mask])),
                      unprovable=int(((offline['miss_greedy_64'] > 0) & mask).sum()),
                      brier={}, missing={}, paired={})
        for tag in TAGS:
            err = offline['squared_error_'+tag][tested]
            result['brier'][tag] = float((err/length[tested]).mean()) if len(err) else None
        for name, tag, k in ARMS:
            missing = offline['miss_'+name][mask]
            result['missing'][name] = dict(cells=int(missing.sum()), rows=int((missing > 0).sum()))
            if k != 16:
                continue
            kept = np.sort(selection[tag][n, :k], axis=1)
            passed = states[name][f, r] == 'PASS'
            result['paired'][name] = {}
            for baseline, other, width in ARMS:
                if width != 16 or name == baseline:
                    continue
                changed = np.any(kept != np.sort(selection[other][n, :width], axis=1), axis=1)
                status = states[baseline][f, r] == 'PASS'
                result['paired'][name][baseline] = dict(
                    changed=int((mask & changed).sum()), gain=int((mask & passed & ~status).sum()),
                    loss=int((mask & ~passed & status).sum()))
        return result

    strata = dict(all=group(np.ones(len(cases), bool)), changeable=group(can_change))
    for g in range(3):
        strata[f'family_{g}'] = group(family == g)
        strata[f'changeable_{g}'] = group(can_change & (family == g))
    for i, name in enumerate(retain.SCENES):
        strata[name] = group(scene == i)
    return offline, strata


def main(out, source, scored, archive):
    start, plan, replies, old, cases = prepare(source, scored, archive)
    selection, fitted = crossfit(source, old, cases)
    receipt = dict(parent=retain.PIN, historical=segment.value.SCORED, prior=E3)
    receipt['predictions'] = segment.d.seal(out/'predictions.npz', fitted)
    receipt['selection'] = segment.d.seal(out/'selection.npz', selection)
    grants = retain.permitted(start, plan, replies, selection, arms=ARMS)
    for name, tag, k in ARMS:
        if k == 16:
            require(np.array_equal(grants['E3_16'], grants[name]), 'changed brake grant')
    receipt['grants'] = segment.d.seal(out/'grants.npz', grants)
    states = retain.replay(source, start, plan, replies, selection, grants, arms=ARMS)
    receipt['decisions'] = segment.d.seal(out/'decisions.npz', states)
    stats = retain.score(source, start, plan, selection, grants, states, arms=ARMS)
    offline, strata = evaluate(source, archive, cases, fitted, selection, grants, states)
    receipt['offline'] = segment.d.seal(out/'offline.npz', offline)
    receipt['summary'] = dump(out/'summary.json', dict(policies=stats, diagnostics=strata,
                                                      times=list(retain.TIMES)))
    dump(out/'done.json', receipt)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
