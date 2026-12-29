"""C17 research reader. Executable only on registered development inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.panels import check
from . import feedback as fb, focus, mechanism as m, natural as b, replay, support

E1 = 'd766df75811c2426036db85a6ba7ce8387f73a47e3d484f5343e234ce5c6871d'
G = '48cbb5b5bb335ff428732a69804644abc070b3532e7f5b47f605de3c03ae3c18'
TASK = {'A': 'a1', 'C': 'transfer1', 'D': 'stale1', 'E': 'focus1',
        'F': 'single1', 'G': 'support1'}


def folder(work, task):
    prefix = 'e467c17_20261228/jobs/ci28'+TASK[task] if task in TASK else {
        'field': 'e467c14_20261227/jobs/cu27field1',
        'tokens': 'e467c15_20261227/jobs/cv27tokens2'}[task]
    return Path((work/prefix/'run').read_text().strip())


class Controlled:
    """Bind the registered direction, held-out family, observations and tile IDs."""
    def __init__(self, work, root, key):
        f = folder(work, key)
        self.key = key
        self.x = replay.load(f, m.RECEIPTS[key], 'observed')
        if key == 'A':
            self.panel = m.d.Archive(root, 'panel')
            self.readers = [m.Reader.load(f, key, i) for i in range(6)]
        else:
            self.readers = [m.Reader.load(f, key)]

    def axis(self, i, s):
        require(0 <= i < len(self.x['base']) and s in (0, 1), 'history or side')
        if self.key == 'A':
            image = self.panel.numeric(f'{i:03d}.npz', ('dep', 'old', 'axes', 'loc'))
            require(np.array_equal(image['loc'], self.x['ids'][i, :, 4]), 'A anchor')
            return image['axes'][s]
        return self.x['axes'][i, s]

    def read(self, i, s, length):
        axis = self.axis(i, s)
        vector = axis*length
        j = m.movement(axis, vector)
        x, seen = self.x, self.key != 'D'
        state = self.readers[i//28 if self.key == 'A' else 0]
        base, ids = x['base'][i, s, j], x['ids'][i, s]
        kwargs = (dict(coarse=x['low'][i, s, :, :j+1], reference=x['low'][i, s, :, -1])
                  if seen else {})
        item = m.ask(state, vector, axis=axis, base=base, ids=ids,
                     old_count=x['old'][i, s, :, :j+1], old_gap=x['gap'][i, s, :, :j+1],
                     contrast=x['H'][i, s], matched=seen, **kwargs)
        return item


def source(address):
    slot, cell = divmod(int(address), b.affinity.CELLS)
    row, col = divmod(cell, b.affinity.COLS)
    require(0 <= slot < 12 and 0 <= row < 30 and 0 <= col < 52, 'address')
    return dict(id=int(address), frame=4*slot, column=col, row=row,
                pixel_uv=[12*col+6, 12*row+6])


class Dynamic:
    """Pure inference using the observed address tensors. No development labels."""
    def __init__(self, work):
        self.field, self.tokens = (folder(work, k) for k in ('field', 'tokens'))
        self.fm = check(self.field, b.tokens.FIELD)['records']
        self.tm = check(self.tokens, b.TOKENS)['records']
        self.weights = focus.model(folder(work, 'E'), E1)

    def history(self, i):
        require(0 <= i < 90, 'development history')
        key = b.KEYS[b.N+i]
        name = key+'.npz'
        row = dict(zip(focus.FIELDS, b.select(self.field/name, self.fm[key], focus.FIELDS),
                       strict=True))
        ids, a, h = b.select(self.tokens/name, self.tm[key], ('ids', 'address', 'H'))
        b.tokens.layout(ids)
        b._canonical(row['actions'])
        require(np.array_equal(row['id'], ids) and h.shape == (144, 2048), 'history address')
        return row, a[:, b.RAY_COLS], h

    def one(self, data, column):
        require(0 <= column < 34, 'candidate')
        row, rays, h = data
        action = row['actions'][column:column+1]
        phi, context, audit = focus.geometry(row, action)
        z = np.concatenate([context, rays], -1)
        scores, logit = focus.predict(action[None], phi[None], z[None], audit[None], h[None],
                                      self.weights)
        order = np.argsort(-scores[0, 0], kind='stable')[:4]
        return float(logit[0, 0]), row['id'][order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['A', 'C', 'D', 'E'])
    parser.add_argument('history', type=int)
    parser.add_argument('--side', type=int, choices=[0, 1])
    parser.add_argument('--length', type=float, choices=fb.LENGTH)
    parser.add_argument('--column', type=int)
    root = Path.cwd()
    parser.add_argument('--work', type=Path, default=root.parent/'workspace/incoming')
    args = parser.parse_args()
    key, i = args.profile, args.history
    row = dict(profile=key, history=i, advisory_only=True, calibrated=False)
    if key == 'E':
        require(args.column is not None and args.side is None and args.length is None,
                'E needs one column only')
        model = Dynamic(args.work)
        data = model.history(i)
        logit, ids = model.one(data, args.column)
        action = data[0]['actions'][args.column]
        row.update(movement_m=action.tolist(), score=float(fb.logistic(logit)), alert=logit >= 0,
                   review=[source(k) for k in ids], stop_audit_only=not action.any(),
                   arrival_verification_required=True)
    else:
        require(None not in (args.side, args.length) and args.column is None,
                'A/C/D require one side and length')
        z = Controlled(args.work, root/'outputs', key).read(i, args.side, args.length)
        y, x = divmod(z.tile, 26)
        row.update(movement_m=z.movement, score=z.risk, alert=z.alert, retain=z.retain,
                   review_requested=z.request, old_conflict=z.conflict, anchor=z.anchor,
                   requires_new_observation=z.requires_new_observation,
                   review=[dict(frame=z.evidence_frame, tile=z.tile, row=y, column=x,
                                pixel_bounds_half_open=[32*x, 32*y, 32*x+32, 32*y+32])])
    print(json.dumps(row, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
