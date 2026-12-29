"""E4.68-A. One C5 Movement from sealed CPU weights, or a full offline audit.

Service(train_path, pin, capture, capture_pin, cache, seg).read(34, 1, 1, True)
uses side 1, prefix 1 (0.6 m) and a center-first review. No history is changed.
The response bank is preloaded for replay. Only issued tiles enter an update.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from wms.safemove import require
from . import contrast, evaluate, intervene, replay, train

CENTER = replay.CENTER
SHAPE = contrast.SHAPE


def offer(model, state, flags, tiles, paid=None):
    """Column 0 is the prior. A miss on position a selects column 1+a."""
    hazard, source, q, _ = model.read(state, flags)
    column = 0 if paid is None else 1+paid
    risk = hazard[0, :, column].logcumsumexp(0).sigmoid()
    score = source[0, :, column].logsumexp(0)
    chance = q[0, -1, column].sigmoid()
    valid = torch.arange(9) != (-1 if paid is None else paid)
    pos = int(score.masked_fill(~valid, -torch.inf).argmax())
    return dict(risk=float(risk[-1]), prefix_risk=risk.tolist(), site=score.tolist(),
                scores_q=chance.tolist(), position=pos, tile=int(tiles[pos]), q=float(chance[pos]))


class Service:
    def __init__(self, train_path, pin, capture, capture_pin, cache, seg):
        folder, cache, seg = map(Path, (train_path, cache, seg))
        meta = replay.m.check(folder, pin)
        require(meta['capture'] == capture_pin and meta['cache'] == train.s.CACHE
                and meta['seg'] == train.SEG and meta['mode'] == 'both' and meta['seed'] == 6801
                and meta['epochs'] == train.EPOCHS and digest(folder/'fits.json') == meta['fits']
                and digest(train.__file__) == meta['script']
                and digest(train.net.__file__) == meta['module'], 'training identity')
        self.raw, self.geom, self.ids = train.inputs(Path(capture), capture_pin, cache)
        ref = replay.m.check(cache, train.s.CACHE)
        self.base, = train.s.fit.cf.b.select(cache/'panel.npz', ref['panel'], ('base',))
        require(self.base.shape == SHAPE and np.isin(self.base, ['PASS', 'REJECT']).all()
                and (self.base == 'PASS').sum() == 640, 'V3 decisions')
        self.bank = train.physical(seg, self.ids)
        fits = json.loads((folder/'fits.json').read_bytes())
        self.models = []
        for k in range(6):
            file = folder/f'fold{k}.pt'
            entry = fits[str(k)]
            require(digest(file) == entry['weights'] and
                    entry['held'] == np.flatnonzero(train.s.chosen.old.FOLD == k).tolist(),
                    'held fold weights')
            model, ck = train.reload(file)
            require((ck['fold'], ck['seed'], ck['mode'], ck['epochs']) ==
                    (k, 6801, 'both', train.EPOCHS), 'checkpoint')
            self.models.append((model, ck['stats']))

    @torch.no_grad()
    def read(self, i, side, prefix, center=False):
        """Prefix is 0, 1 or 2 for 0.4, 0.6 or 0.8 m. Reviews require V3 PASS."""
        require(all(type(x) in (int, np.int32, np.int64) and 0 <= x < limit
                    for x, limit in zip((i, side, prefix), SHAPE, strict=True))
                and isinstance(center, bool), 'C5 request')
        i, side, prefix = map(int, (i, side, prefix))
        end = prefix+1
        model, stats = self.models[train.s.chosen.old.FOLD[i]]
        row = i*2+side
        geom = self.geom[row:row+1, :end]
        state = model.observe(*train.normalize(self.raw[row:row+1].double(), geom, stats))
        flags = torch.zeros(state.shape[:-1], dtype=torch.bool)
        tiles = self.ids[i, side]
        initial = str(self.base[i, side, prefix])
        result = dict(history=i, side=side, prefix=prefix, metres=contrast.METRES[prefix],
                      movement=geom[0, -1, 0, -2:].tolist(), center=center, initial=initial,
                      prior=offer(model, state, flags, tiles), final=initial, reads=[])
        if initial != 'PASS':
            return result

        def pay(pos):
            key = i, side, slice(end), pos
            count, refuted = self.bank['counts'][key], self.bank['refuted'][key]
            result['reads'].append(dict(position=pos, tile=int(tiles[pos]), count=count.tolist(),
                                        refuted=refuted.tolist()))
            if count[-1] > 0:
                result['final'] = 'REJECT'
                return True
            flags[0, :, pos] = torch.from_numpy(refuted)
            return False

        query = result['prior']
        if center:
            if pay(CENTER):
                return result
            query = offer(model, state, flags, tiles, CENTER)
            result['post'] = query
        if query['risk'] >= .5 or query['q'] >= .5:
            pay(query['position'])
        return result


def reference(service, predictions):
    """Independent vectorized replay using the sealed predictions and paid centers."""
    base, bank = service.base, service.bank
    allow = base == 'PASS'
    center = replay.pay(allow, np.full(SHAPE, CENTER), bank)
    miss = center[1] == 0
    require(int(miss.sum()) == 616, 'center miss scope')
    allowed_prefix = np.logical_or.accumulate(miss[..., ::-1], axis=-1)[..., ::-1]
    refute = allowed_prefix & bank['refuted'][..., CENTER]
    decoded = evaluate.decode(predictions, refute)
    plans = {}
    for stage, active in [('self', allow), ('post', miss)]:
        info, masks = replay.plan(decoded, decoded, stage, active, ())
        plans[stage+'__both__site'] = info['site']
        plans[stage+'__both__buy_union'] = masks['union']
    paid = replay.charge(plans, base, bank, center)
    return decoded, paid, center


def verify(row, service, ref):
    """Check the prefix curve, all nine scores, purchases, replies and verdict."""
    decoded, paid, center = ref
    key = i, s, j = row['history'], row['side'], row['prefix']
    mode = 'post' if row['center'] else 'self'
    name = mode+'__both__union__'
    require(row['initial'] == service.base[key] and row['final'] == paid[name+'final'][key],
            'verdict divergence')
    post = mode == 'post' and center[1][key] == 0
    require(('post' in row) == post, 'unsupported posterior')
    for field in ('prior', 'post') if post else ('prior',):
        prefix = '' if field == 'prior' else 'post_'
        q = row[field]
        scores = decoded[prefix+'site'][key]
        chance = decoded[prefix+'q'][key]
        valid = np.arange(9) != (CENTER if prefix else -1)
        best = int(np.where(valid, scores, -np.inf).argmax())
        require(q['position'] == best and q['tile'] == service.ids[i, s, best], 'nomination')
        risk = decoded[prefix+'risk'][i, s, :j+1]
        actual = np.r_[q['risk'], q['prefix_risk'], q['site'], q['scores_q'], q['q']]
        target = np.r_[risk[-1], risk, scores, chance, chance[best]]
        np.testing.assert_allclose(actual, target, atol=1.e-9, rtol=1.e-8, equal_nan=False)
    orders = ([center] if mode == 'post' else [])+[paid[name+'paid']]
    expected = [p[(slice(None), *key)] for p in orders if p[0][key] >= 0]
    require(len(row['reads']) == len(expected), 'payment count')
    for r, (a, count, flag) in zip(row['reads'], expected, strict=True):
        require((r['position'], r['tile'], r['count'][-1], r['refuted'][-1]) ==
                (a, service.ids[i, s, a], count, flag) and
                r['count'] == service.bank['counts'][i, s, :j+1, a].tolist() and
                r['refuted'] == service.bank['refuted'][i, s, :j+1, a].tolist(), 'paid reply')


def report(rows, service, truth):
    """Labels and unissued tile support are used here only, after sealing."""
    examples = {}
    summary = {}
    for center in (False, True):
        mode = 'center' if center else 'self'
        records = [r for r in rows if r['center'] == center]
        require([(r['history'], r['side'], r['prefix']) for r in records] ==
                list(np.ndindex(SHAPE)), 'request coverage')
        final = np.array([r['final'] for r in records]).reshape(SHAPE)
        missing, located, mixed = 0, 0, 0
        for key, row in zip(np.ndindex(SHAPE), records, strict=True):
            danger = truth[key] == 'PENETRATION'
            miss = danger and row['prior']['risk'] < .5
            hit = bool(service.bank['counts'][(*key, row['prior']['position'])] > 0)
            missing += int(miss)
            located += int(miss and hit)
            mixed_reply = 'post' in row and len(set(row['reads'][0]['refuted'])) > 1
            mixed += int(mixed_reply)
            tags = [f'34_{key[1]}_{key[2]}'] if key[0] == 34 else []
            if miss:
                tags.append('miss_located' if hit else 'miss_unlocated')
            if danger and row['initial'] == 'PASS':
                tags.append('unsafe_pass' if row['final'] == 'PASS' else 'corrected')
            if mixed_reply:
                tags.append('mixed')
            if truth[key] == 'CONTACT' and row['final'] == 'REJECT':
                tags.append('contact_rejected')
            for tag in tags:
                examples.setdefault(mode+'_'+tag, dict(row, truth=str(truth[key]), prior_hit=hit))
        reads = sum(len(r['reads']) for r in records)
        summary[mode] = dict(replay.d.counts(truth, service.base, final),
                             reads=reads, pixels=1024*reads, risk_miss=missing,
                             miss_located=located, mixed=mixed,
                             post=sum('post' in r for r in records))
    return dict(summary, examples=examples)


def main(out, folder, pin, capture, capture_pin, cache, seg, labels):
    service = Service(folder, pin, capture, capture_pin, cache, seg)
    trace = out/'requests.jsonl'
    rows = []
    with trace.open('x') as file:
        for key in np.ndindex(SHAPE):
            for center in (False, True):
                row = service.read(*key, center=center)
                file.write(json.dumps(row, allow_nan=False)+'\n')
                rows.append(row)
    files = {trace.name: digest(trace)}
    receipt, forecasts = evaluate.read(folder, pin)
    ref = reference(service, forecasts)
    for row in rows:
        verify(row, service, ref)
    meta = replay.m.check(labels, replay.m.PIN)
    target = replay.m._npz(labels/'private.npz', meta['private'], ('base', 'truth', 'ids', 'event'))
    require(np.array_equal(target['base'], service.base) and np.array_equal(target['ids'], service.ids),
            'reference alignment')
    truth = target['truth']
    result = report(rows, service, truth)
    probes, hashes = intervene.run(out, folder, pin, capture, capture_pin, cache,
                                    service.ids, service.bank['counts'], truth)
    files.update(hashes)
    files['summary.json'] = dump(out/'summary.json', dict(
        service=result, intervention=probes, verified=1008, requests=len(rows),
        scope='Independent C5 replays with cached historical observations. Each request pays '
              'for its own tiles. Examples include all requests for history 34 and the first '
              'available case of each listed kind. Unissued prior hits use offline labels.'))
    print('sealed', dump(out/'done.json', dict(
        script=digest(__file__), intervention=digest(intervene.__file__), train=pin,
        capture=capture_pin, cache=train.s.CACHE, seg=train.SEG, labels=replay.m.PIN,
        predictions=receipt['predictions'], files=files)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    if sys.argv[1] == 'one':
        _, _, folder, pin, capture, cp, cache, seg, history, side, j, mode = sys.argv
        require(mode in ('center', 'self'), 'review mode')
        service = Service(folder, pin, capture, cp, cache, seg)
        print(json.dumps(service.read(int(history), int(side), int(j), mode == 'center'),
                         allow_nan=False))
    else:
        _, out, folder, pin, capture, cp, cache, seg, labels = sys.argv
        main(Path(out), Path(folder), pin, Path(capture), cp, Path(cache), Path(seg), Path(labels))
