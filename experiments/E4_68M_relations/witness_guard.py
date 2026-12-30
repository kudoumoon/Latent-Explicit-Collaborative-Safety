"""M4 post hoc, F3 train. Only done.json is public. No fitting or execution.

python -B -m experiments.E4_68M_relations.witness_guard OUT EVAL PUBLIC UPDATE OBSERVED
EVAL is m68weval1, PUBLIC the F public.npz file. UPDATE/pred.npz and
OBSERVED/observed.npz are the two archived I8 inputs. No new requests.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import SHAPE, check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68I_convergence import transfer as i8
from experiments.E4_68I_convergence.bind import save

EVAL = 'f922eca6e2dc914bdb28b5affcb0def8619477ea130553779dddddd015f787ec'
I8_CSV = 'a59d6e3350d1217c7ad85150ea7c1d58dcdc54c1b3f9ffdc9578b195bacfefaf'
CLASSES = ('fixed_only', 'active_only', 'both', 'free', 'contact')


def supports(public, observed):
    """Keep I8's centre rays separate from the 143 non-centres on each paid tile."""
    with np.load(public) as p, np.load(observed) as o:
        frames = i8.f.FRAMES
        z = p['z'][:, frames].reshape(39, 3, 1560).astype(float)
        end, k, ids, raw = p['action'], p['k'], o['ids'], o['raw']
        check(np.allclose(p['pose'][:, frames], np.eye(4), rtol=0., atol=1.e-9)
              and np.array_equal(z > 0, p['valid'][:, frames].reshape(z.shape))
              and raw.shape == (39, 3, 4, 144) and np.isfinite(raw).all() and (raw >= 0).all()
              and np.array_equal(raw[..., 78], np.take_along_axis(z, ids[:, None], axis=2)),
              'I8 registration or centre ordering')
    y, x = np.divmod(np.arange(1560), 52)
    dy, dx = np.divmod(np.delete(np.arange(144), 78), 12)
    centres, extra = [], []
    for h, tiles in enumerate(ids):
        check(len(set(tiles)) == 4 and min(tiles) >= 0 and max(tiles) < 1560, 'I8 addresses')
        centres.append(i8.supports(z[h], (12*x+6, 12*y+6), k[h], end[h]))
        xy = ((12*x[tiles, None]+dx).ravel(), (12*y[tiles, None]+dy).ravel())
        other = np.delete(raw[h], 78, axis=-1).reshape(3, -1)
        extra.append(i8.supports(other, xy, k[h], end[h]))
    return tuple({key: np.stack([v[key] for v in rows]) for key in rows[0]}
                 for rows in (centres, extra))


def verify_i8(arms, code, contact):
    """Reproduce the exact archived I8 action ledger, including its row order."""
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['h', 'a', 'contact', 'y', *arms])
    for h, a in np.ndindex(code.shape):
        writer.writerow([h, a, int(contact[h, a]), int(code[h, a] > 0),
                         *(int(v[h, a]) for v in arms.values())])
    check(hashlib.sha256(stream.getvalue().encode()).hexdigest() == I8_CSV, 'I8 ledger')


def guards(centres, extra, pred, old):
    c, e, g = centres['sphere'], extra['sphere'], pred['g4']
    return dict(centre=c, extra=e, extra_only=e & ~c, centre_or_extra=c | e,
                g4=g, g4_centre=g & c, g4_extra=g & e, g4_union=g & (c | e),
                h5=pred['measured'], i8=old['measured_sphere'], i8_paid=old['measured_paid_sphere'],
                **{key: v for key, v in centres.items() if key != 'sphere'})


def apply(risk, state, hints):
    base = risk >= .5
    fixed = state[..., 1] + state[..., 3]
    check(np.isfinite(state).all() and (state >= 0).all()
          and np.allclose(state.sum(-1), 1., rtol=0., atol=1.e-6)
          and np.allclose(1.-state[..., 0], risk, rtol=0., atol=1.e-6)
          and not ((fixed >= .5) & ~base).any(), 'M4 fixed floor')
    gates = dict(none=np.zeros_like(base), fixed=fixed >= .5,
                 fixed_centre=(fixed >= .5) & hints['centre'], **hints)
    return fixed, {name: base | gate for name, gate in gates.items()}


def changes(code, contact, base, alarm):
    """Count each newly warned candidate once. The first three classes are hazards."""
    check(not (base & ~alarm).any(), 'withdrawal')
    masks = [code == k for k in (1, 2, 3)] + [(code == 0) & ~contact, contact]
    return {key: int((mask & alarm & ~base).sum()) for key, mask in zip(CLASSES, masks, strict=True)}


def report(code, contact, component, base, alarm):
    danger = code > 0
    added = alarm & ~base
    return dict(miss=int((danger & ~alarm).sum()), free=int((~danger & ~contact & alarm).sum()),
                contact=int((contact & alarm).sum()), added=changes(code, contact, base, alarm),
                original=changes(code[:, 0], contact[:, 0], base[:, 0], alarm[:, 0]),
                helped_components=len(np.unique(component[(added & danger).any(1)])),
                harmed_components=len(np.unique(component[(added & ~danger).any(1)])))


def main(out, evaluation, public, update, observed):
    pred_file, sample = update/'pred.npz', observed/'observed.npz'
    receipt, source = evaluation/'done.json', evaluation/'cases.npz'
    check(digest(receipt) == EVAL and digest(public) == i8.PUBLIC
          and digest(pred_file) == i8.PRED and digest(sample) == i8.SAMPLE, 'input editions')
    meta = json.loads(receipt.read_bytes())
    check(meta['sources']['public'] == i8.PUBLIC and meta['sources']['target'] == i8.TARGET
          and digest(source) == meta['files']['cases.npz'] and meta['threshold'] == .5, 'M4 roster')
    centres, extra = supports(public, sample)
    with np.load(pred_file) as p:
        pred = {k: p[k] >= .5 for k in ('g4', 'static', 'before', 'measured', 'static_measured')}
    old = i8.policies(centres, extra, pred)
    hints = guards(centres, extra, pred, old)
    alarms, cases = {}, dict(hints=np.stack(list(hints.values())))
    with np.load(source) as data:
        for arm in meta['arms']:
            fixed, flags = apply(data[arm+'_risk'], data[arm+'_state'], hints)
            check(np.array_equal(flags['none'], data[arm]), 'M4 alarm')
            alarms[arm] = flags
            cases[arm] = np.stack(list(flags.values()))
            cases[arm+'_fixed'] = fixed
        # Scoring labels and groups are opened only after all predictions are fixed.
        code, contact, component = data['code'], data['contact'], data['component']
    verify_i8(old, code, contact)
    check(code.shape == contact.shape == SHAPE and component.shape == (39,)
          and len(np.unique(component)) == 11 and not ((code > 0) & contact).any(), 'roster')
    event = np.arange(39)//3
    cases.update(code=code, contact=contact, component=component, event=event)
    pin = save(out, 'cases.npz', **cases)
    methods, groups = {}, {}
    for arm, flags in alarms.items():
        base = flags['none']
        methods[arm] = {k: report(code, contact, component, base, v) for k, v in flags.items()}
        groups[arm] = {}
        for key, ids in [('component', component), ('event', event)]:
            groups[arm][key] = [[list(changes(code[ids == j], contact[ids == j], base[ids == j],
                                               v[ids == j]).values()) for v in flags.values()]
                                for j in np.unique(ids)]
        print(arm, methods[arm]['centre'], flush=True)
    group_pin = save(out, 'groups.npz', **{a+'_'+k: np.asarray(v) for a, g in groups.items()
                                          for k, v in g.items()})
    seal(out, methods=methods, arms=meta['arms'], policies=list(alarms['witness']), hints=list(hints),
         baseline={a: {k: meta['methods'][a]['mean'][k] for k in ('by_state', 'original')}
                   for a in alarms},
         evaluation=EVAL, cases=meta['files']['cases.npz'], public=i8.PUBLIC, pred=i8.PRED,
         observed=i8.SAMPLE, ledger=I8_CSV, script=digest(Path(__file__)),
         files={'cases.npz': pin, 'groups.npz': group_pin},
         primary=['none', 'fixed', 'fixed_centre', 'centre'],
         scope='F3 train, post hoc. Frozen seed-mean M4 OR each guard. No execution or permission.',
         interpretation='Centre is three-frame consistent sphere support alone. Fixed is already '
                        'a floor. fixed_centre requires both. Other centre rules are controls. '
                        'Extra uses archived 156 tickets (66924 depth values). G4, H5, I8 and '
                        'paid branches use legacy folds and are descriptive only. i8 includes H5.',
         counts='Added alarms relative to each unprotected arm. Original is column 0. Components '
                'with any gain and any harm can overlap. Groups axes: sorted ID, policies, classes.',
         classes=CLASSES)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
