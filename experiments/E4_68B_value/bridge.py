"""B5. Stress-test training explanations, V3 filtering and source dependence."""
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68A_relation import evaluate as ae
from wms.safemove import require
from . import assess as b, controls, groups, learn as l, memory


def probe(out, base, cache, seg, labels, args):
    records, _, pins = b.load(base, 'score', args)
    weights = {}
    for path, pin in zip(args[::2], args[1::2]):
        p = Path(path)
        meta = l.a.s.chosen.old.check(p, pin)
        for arm in ('split', 'survival'):
            if arm in meta['arms']:
                weights[arm+str(meta['seed'])] = b.checkpoints(p, meta, arm)
    require(len(weights) == 6, 'supplemental models')
    raw, geom, ids = l.observations(base, cache)
    y = l.supplemental(labels, ids)
    bank = l.a.physical(seg, ids)
    result, files = groups.run(out, raw, geom, ids, bank['counts'], y['truth'], weights)
    return result, files, {n: pins[n] for n in weights}


def panel(base, args):
    records, _, pins = b.load(base, 'score', args[:12])
    for i in range(1, 4):
        for task, mode in [(f'a68sensor{i}1', 'pixels'), (f'a68sensor{i}3', 'wrong'),
                           (f'a68fit{i}5', 'geometry_only')]:
            folder, pin = l.prior(base, task)
            meta, a = ae.read(folder, pin)
            require(meta['mode'] == mode and meta['seed'] == 6800+i, 'prior sensory control')
            name = 'old'+mode+str(meta['seed'])
            records[name], pins[name] = ('A', a), pin
    require(len(args) == 16, 'two control jobs')
    for source, pin in zip(args[12::2], args[13::2]):
        folder = Path(source)
        stamp = l.a.s.chosen.old.check(folder, pin)
        require(stamp['script'] == digest(controls.__file__) and stamp['model'] == digest(l.__file__)
                and stamp['sensor'] == digest(controls.sensors.__file__)
                and stamp['capture'] == l.prior(base, 'a68capture3')[1] and
                stamp['cache'] == l.a.s.CACHE and stamp['seg'] == l.a.SEG
                and stamp['labels'] == l.replay.m.PIN and stamp['epochs'] == l.a.EPOCHS
                and stamp['seeds'] == list(l.a.SEEDS), 'control provenance')
        for mode in stamp['modes']:
            for seed in l.a.SEEDS:
                name = mode+str(seed)
                path = folder/(name+'.npz')
                require(name not in records and stamp['files'][path.name] == digest(path), 'source')
                with np.load(path, allow_pickle=False) as file:
                    records[name], pins[name] = ('split', dict(file)), pin
    expected = {mode+str(seed) for mode in controls.MODES for seed in l.a.SEEDS}
    require(expected <= records.keys(), 'missing control')
    return records, pins


def signals(records):
    sources = {}
    for name, (arm, x) in records.items():
        if arm == 'isolated':
            continue
        sources[name] = dict(value=b.future(x))
        if arm == 'split' or name.startswith('A'):
            # Same-snapshot hypothetical extensions. Repeated risk has no address.
            # Inspect this queue crossed with a separate physical nomination.
            p = b.decode(arm, x, np.zeros((168, 2, 3), bool))['risk'][..., 1:]
            sources['risk'+name] = dict(value=np.repeat(p[..., None], 9, axis=-1))
    return sources


def main(out, base, cache, seg, labels, mode, *args):
    torch.set_num_threads(3)
    require(mode in ('extra', 'sensor', 'bridge'), 'mode')
    if mode == 'extra':
        result, files, pins = probe(out, base, cache, seg, labels, args)
    else:
        records, pins = panel(base, args)
        if mode == 'sensor':
            subset = {name: v for name, v in records.items()
                      if name.startswith(('pixels', 'wrong', 'geometry'))}
            result, files = b.score(out, base, cache, seg, labels, subset)
            pins = {name: pins[name] for name in subset}
        else:
            result, files = memory.run(out, base, cache, seg, labels, signals(records))
    files['summary.json'] = dump(out/'summary.json', result)
    print('sealed', dump(out/'done.json', dict(
        mode=mode, models=pins, files=files, script=digest(__file__), assess=digest(b.__file__),
        groups=digest(groups.__file__), memory=digest(memory.__file__))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])
