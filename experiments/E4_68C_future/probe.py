"""Replay group interventions and single-command model serving from sealed checkpoints."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68A_relation import service as a_service
from experiments.E4_68B_value import assess, groups, service
from wms.safemove import require
from . import dispatch, train

H_ARMS = ('clearance', 'none', 'shuffle', 'delta')


def checkpoints(folder, pin, arm):
    path = Path(folder)
    meta = dispatch.r.m.check(path, pin)
    require(arm in H_ARMS and arm in meta['arms'] and meta['script'] == digest(train.__file__)
            and meta['reader'] == digest(train.b.__file__) and meta['seg'] == train.a.SEG
            and meta['cache'] == train.a.s.CACHE and meta['fits'] == digest(path/'fits.json')
            and meta['epochs'] == train.a.EPOCHS, 'checkpoint provenance')
    fits = json.loads((path/'fits.json').read_bytes())
    states = []
    for k in range(6):
        key = arm+str(k)
        file = path/(key+'.pt')
        require(digest(file) == fits[key]['weights'] and fits[key]['held'] ==
                np.flatnonzero(train.a.s.chosen.old.FOLD == k).tolist(), 'held layout')
        model, ck = train.reload(file)
        require((ck['fold'], ck['arm'], ck['seed'], ck['epochs']) ==
                (k, arm, meta['seed'], train.a.EPOCHS), 'checkpoint config')
        states.append((model, ck['stats']))
    return states


def open_reader(folder, pin, root, cache, seg, arm='clearance'):
    """CPU replay. One query reads only its own movement prefix and issued replies."""
    raw, geom, ids = train.b.observations(root, cache)
    bank = train.a.physical(seg, ids)
    panel, _ = dispatch.r.controls(cache, seg)
    require(np.array_equal(panel['ids'], ids), 'tile identity')
    bank['base'] = panel['base']
    return service.Service(raw, geom, ids, checkpoints(folder, pin, arm), bank)


@torch.no_grad()
def main(out, root, cache, seg, labels, *pairs):
    torch.set_num_threads(2)
    models, pins = dispatch.load(root, pairs)
    readers = {}
    for folder, pin in zip(pairs[::2], pairs[1::2]):
        meta = dispatch.r.m.check(Path(folder), pin)
        if meta['script'] == digest(train.b.__file__):
            readers['split'+str(meta['seed'])] = assess.checkpoints(Path(folder), meta, 'split')
        if meta['script'] == digest(train.__file__):
            for arm in H_ARMS:
                if arm in meta['arms']:
                    readers[arm+str(meta['seed'])] = checkpoints(folder, pin, arm)
                    if arm == 'clearance' and meta['seed'] == 6801:
                        svc = open_reader(folder, pin, root, cache, seg)
    require(len(readers) == 15, 'intervention set')
    reference = service.reference(svc, models['clearance6801']['pred'])
    count = 0
    for key in np.ndindex(dispatch.SHAPE):
        for center in (True, False):
            row = svc.read(*key, center=center)
            a_service.verify(row, svc, reference)
            count += 1
    print('single movement check', count, flush=True)
    y = train.b.supplemental(labels, svc.ids)
    results, files = groups.run(out, svc.raw, svc.geom, svc.ids, svc.bank['counts'], y['truth'], readers)
    results['single_request_comparisons'] = count
    print(dump(out/'done.json', dict(script=digest(__file__), groups=digest(groups.__file__),
          inputs=pins, files=files, summary=dump(out/'summary.json', results))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])
