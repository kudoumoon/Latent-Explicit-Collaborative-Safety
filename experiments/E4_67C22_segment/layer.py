"""C22-L. Cross frozen V11 queues and address nominations before scoring."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np


PINS = {
    's67c7fmodel1': '5c2cc522cdda37ddd470bde74607507293391c035686d8da81ea4c2e98a59adb',
    's67c4fit1': '5da9a781466bbe9a3d94778639a36def2ccdaae4c5cbb2a72f1e0d9ad441f091',
    's67c2geo3': 'd6243e437a68363c1dce1835c0a61fd58dc131aaf6343f12e0f2f54d381eac9e',
}
NATIVE = '98d55cf6eadabdf3982edfb2873cb56dba02be0aa08a9b8708073f58a8860501'
METHODS = ('B15', 'B33', 'concat', 'relation', 'wrong_layer', 'geometry', 'C4')
MOVE = np.flatnonzero(np.arange(34) != 1)
K = 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, pin):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == pin, f'digest mismatch {path.name}')
    return blob


def archive(folder, key):
    require((folder/'exit').read_text().strip() == '0', key)
    return json.loads(checked(folder/'index.json', PINS[key]))


def fields(path, pin, names):
    with np.load(io.BytesIO(checked(path, pin)), allow_pickle=False) as f:
        return tuple(f[k] for k in names)


def save_json(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, allow_nan=False, indent=2)
    return digest(path)


def seal(path, data):
    with path.open('xb') as stream:
        np.savez_compressed(stream, **data)
    return digest(path)


def schedule(risk):
    """Axes are history, original movement (including STOP), and readout."""
    require(risk.ndim == 3 and risk.shape[1] == 34 and np.isnan(risk[:, 1]).all()
            and ((0 <= risk[:, MOVE]) & (risk[:, MOVE] <= 1)).all(), 'risk or STOP')
    order = MOVE[np.argsort(-risk[:, MOVE], axis=1, kind='stable')]
    selected = np.zeros(risk.shape, dtype=bool)
    np.put_along_axis(selected, order[:, :K], True, axis=1)
    boundary = np.take_along_axis(risk, order[:, K-1:K+1], axis=1)
    return selected, boundary[:, 0] == boundary[:, 1]


def plan(model, control):
    ix = archive(model, 's67c7fmodel1')
    c4 = archive(control, 's67c4fit1')['predictions']
    keys = sorted(ix['files'])
    require(len(keys) == 23 and keys == sorted(c4) and ix['native'] == NATIVE
            and ix['geom'] == PINS['s67c2geo3'], 'panel identity')
    columns = [ix['methods'].index(m) for m in METHODS[:-1]]
    risks, tops, data = [], [], {}
    for key in keys:
        risk, top = fields(model/(key+'.npz'), ix['files'][key], ('risk', 'top'))
        mask, z, s = fields(control/(key+'.npz'), c4[key], ('mask', 'joint', 'joint_source'))
        require(risk.shape == top.shape == (34, len(ix['methods'])) and top.dtype.kind == 'i'
                and z.shape == (34,) and np.isfinite(z[MOVE]).all() and np.isnan(z[1])
                and mask.dtype == bool and mask.shape == s.shape and mask.shape[0] == 34
                and np.array_equal(mask.any(1), np.arange(34) != 1)
                and np.isfinite(s[mask]).all() and np.isneginf(s[~mask]).all(), 'C4 source')
        p = np.full(34, np.nan)
        p[MOVE] = np.exp(-np.logaddexp(0., -z[MOVE]))
        address = np.column_stack((top[:, columns], np.where(mask.any(1), s.argmax(1), -1)))
        require((address[1] == -1).all() and ((0 <= address[MOVE]) &
                (address[MOVE] < mask.shape[1])).all()
                and mask[MOVE[:, None], address[MOVE]].all(), 'ineligible nomination')
        risks.append(np.column_stack((risk[:, columns], p)))
        tops.append(address)
        data['mask_'+key] = mask
    risk = np.stack(risks)
    selected, ties = schedule(risk)
    return dict(data, keys=np.array(keys), methods=np.array(METHODS), top=np.stack(tops),
                risk=risk, selected=selected, ties=ties)


def outcomes(geom, locked):
    """Read evaluation only after registration of all queues and nominations."""
    ix = archive(geom, 's67c2geo3')
    keys = locked['keys'].tolist()
    require(keys == sorted(k for k, r in ix.items() if r['split'] == 'dev'), 'dev rows')
    labels, witness, hits = [], [], []
    for i, key in enumerate(keys):
        y, count = fields(geom/(key+'.eval.npz'), ix[key]['evaluation'], ('labels', 'count'))
        mask = locked['mask_'+key]
        require(y.shape == (34,) and y[1] == 'FREE' and count.shape == mask.shape
                and np.isfinite(count).all() and (count >= 0).all(), 'evaluation layout')
        support = count > 0
        require(np.array_equal(support.any(1), (support & mask).any(1))
                and not support[y != 'BLOCK'].any(), 'support registration')
        hit = np.zeros(locked['top'][i].shape, bool)
        hit[MOVE] = support[MOVE[:, None], locked['top'][i, MOVE]]
        labels.append(y)
        witness.append(support.any(1))
        hits.append(hit)
    return dict(labels=np.stack(labels), witness=np.stack(witness), hit=np.stack(hits),
                group=np.array([ix[k]['group'] for k in keys]))


def paired(candidate, reference, block, group):
    """Count case changes and macro differences on groups containing BLOCK."""
    require(not ((candidate | reference) & ~block).any(), 'non-BLOCK hit')
    added, lost = candidate & ~reference, reference & ~candidate
    groups = np.unique(group[block.any(1)])
    rates = []
    for g in groups:
        m = group == g
        rates.append((int(added[m].sum())-int(lost[m].sum()))/int(block[m].sum()))
    rates = np.asarray(rates)
    require(len(rates) > 1, 'group sensitivity')
    leave = (rates.sum()-rates)/(len(rates)-1)
    return dict(gain=int(added.sum()), loss=int(lost.sum()), group_win=int((rates > 0).sum()),
                group_tie=int((rates == 0).sum()), group_loss=int((rates < 0).sum()),
                macro_delta=float(rates.mean()), leave_one=[float(leave.min()), float(leave.max())])


def ceiling(mask):
    return int(np.minimum(K, mask.sum(1)).sum())


def mirrors(labels):
    """C4-A equal-length pairs. Return history, BLOCK action, FREE action."""
    a = np.arange(6, 20)
    h, j = np.nonzero(((labels[:, a] == 'BLOCK') & (labels[:, a+14] == 'FREE')) |
                      ((labels[:, a] == 'FREE') & (labels[:, a+14] == 'BLOCK')))
    left = labels[h, a[j]] == 'BLOCK'
    return h, np.where(left, a[j], a[j]+14), np.where(left, a[j]+14, a[j])


def score(x, y):
    r, q, tie = x['risk'], x['selected'], x['ties']
    labels, w, hit, group = (y[k] for k in ('labels', 'witness', 'hit', 'group'))
    block = labels == 'BLOCK'
    free = (labels == 'FREE') & (np.arange(34) != 1)
    contact = labels == 'CONTACT'
    h, a, b = mirrors(labels)
    require((len(group), len(np.unique(group)), len(np.unique(group[block.any(1)])),
             block.sum(), free.sum(), contact.sum(), w.sum(), len(h)) ==
            (23, 11, 9, 139, 617, 3, 105, 55), 'C7-F denominators')
    require((q.sum(1) == K).all() and not q[:, 1].any() and not (hit & ~w[..., None]).any(),
            'queue cost or witness')
    strict = r[h, a] > r[h, b]
    tied = r[h, a] == r[h, b]
    # Published C7-F totals in METHODS order, including its half-credit mirror ties.
    for values, anchor in (
            (hit.sum((0, 1)), [62, 72, 78, 69, 66, 63, 87]),
            ((r[block] >= .5).sum(0), [15, 42, 31, 36, 37, 10, 47]),
            ((r[free] >= .5).sum(0), [30, 60, 34, 36, 36, 14, 49]),
            ((r[contact] >= .5).sum(0), [0]*7),
            (strict.sum(0)+.5*tied.sum(0), [29, 21, 26, 26, 26, 29, 28])):
        require(np.array_equal(values, anchor), 'C7-F replication')
    joint = q[:, :, :, None] & hit[:, :, None, :]
    mirror = strict[:, :, None] & hit[h, a, None, :]
    cross, single = {}, {}
    upper = ceiling(w)
    for i, name in enumerate(METHODS):
        qi, hi = q[..., i], hit[..., i]
        row_max = int((qi & w).sum())
        single[name] = dict(queued_block=int(qi[block].sum()), queued_free=int(qi[free].sum()),
                            queued_contact=int(qi[contact].sum()), queued_original=int(qi[:, 0].sum()),
                            boundary_ties=int(tie[:, i].sum()), queue_ceiling=row_max,
                            top_hits=int(hi.sum()), address_ceiling=ceiling(hi),
                            mirror_strict=int(strict[:, i].sum()), mirror_ties=int(tied[:, i].sum()))
        cross[name] = {}
        for j, address in enumerate(METHODS):
            found = joint[..., i, j]
            require(found.sum() <= min(row_max, ceiling(hit[..., j]), upper), 'budget ceiling')
            cross[name][address] = dict(
                hits=int(found.sum()), original_hits=int(found[:, 0].sum()),
                without_alarm=int((found & (r[..., i] < .5)).sum()),
                mirror_joint=int(mirror[:, i, j].sum()),
                mirror_queued_joint=int((mirror[:, i, j] & qi[h, a]).sum()),
                vs_C4=paired(found, joint[..., -1, -1], block, group),
                vs_queue_self=paired(found, joint[..., i, i], block, group),
                vs_address_self=paired(found, joint[..., j, j], block, group))
    panel = dict(histories=23, groups=11, block_groups=9, movements=759, stop=23,
                 BLOCK=139, FREE=617, CONTACT=3, witnessed=105, mirrors=55,
                 witnessed_mirrors=int(w[h, a].sum()), cost=K*len(group), per_history=K,
                 block_ceiling=ceiling(block), witness_ceiling=upper,
                 union_nomination_ceiling=ceiling(hit.any(2)))
    detail = dict(y, joint=joint, mirrors=np.column_stack((h, a, b)),
                  mirror_strict=strict, mirror_joint=mirror)
    return dict(panel=panel, methods=METHODS, single=single, cross=cross), detail


def main(out, model, control, geom):
    path = out/'predictions.npz'
    inputs = plan(model, control)
    pin = seal(path, inputs)
    print('predictions.npz', pin, flush=True)
    locked = dict(zip(inputs, fields(path, pin, inputs), strict=True))
    for key, value in inputs.items():
        np.testing.assert_array_equal(value, locked[key])
    summary, detail = score(locked, outcomes(geom, locked))
    private = seal(out/'private.npz', detail)
    receipt = save_json(out/'summary.json', summary)
    done = save_json(out/'done.json', dict(stage='C22-L', parents=PINS, predictions=pin,
                                          private=private, summary=receipt,
                                          script=digest(Path(__file__))))
    print('done.json', done, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
