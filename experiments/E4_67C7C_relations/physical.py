"""Paired changes at one mutually supported physical address, two heights."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7B_residual.predict import (
    C4, GPU, INPUT, index, tensor, pool, projection, read, split, check, sha, close)
from experiments.E4_67C7B_residual.score import contrast, summary, save
from experiments.E4_67C7C_relations.panel import EVENTS, LENGTHS, HEIGHT

SHORT = '8ffd0deb3ecbec0d16164256a1745bc10b95f6fbed41edfa9643d7d6870ca884'
AUDIT = 'e07e07ba5ce8d1ee5e0907cc07770538f0a04384a40ea26e0bfe29a6465c78d2'
SIDES = np.tile([0, 1], 24)
FAMILY = np.repeat(np.arange(6), 8)


def activations(folder, pin, source, records, model, j):
    meta = index(folder, pin)
    check(meta['source'] == source and len(meta['records']) == 168, 'history')
    feature, pixels = [], []
    for i, item in enumerate(meta['records']):
        row = records[i]
        check(row['loc'] == records[i-i % 7]['loc'] and all(k//26 == 7 for k in row['loc']),
              'common location')
        check(item['prefix'] == meta['records'][i-i % 7]['prefix'], 'prefix')
        h = tensor(folder/f'{i:03d}.pt', item['file'], (4, 30, 52, 2048))
        z = projection((pool(h[2:3])-model['H_mu'])/model['H_scale'], {'H': model['joint__H']})
        feature.append([u.reshape(390, 8)[row['loc']] for u in (z, *split(z))])
        pixels.append(row['rgb'][j])
    return np.asarray(feature).reshape(24, 7, 3, 2, 8), np.asarray(pixels).reshape(24, 7, 2)


def values(feature, pixels):
    close(feature[:, :, 0], feature[:, :, 1]+feature[:, :, 2])
    signals = {'rgb': contrast(pixels)}
    for j, name in enumerate(('full', 'axis', 'residual')):
        field = feature[:, :, j]
        signals[name] = contrast(np.linalg.norm(field-field[:, :1], axis=-1))
    out = {}
    for name, (remove, color, move) in signals.items():
        out[name] = dict(remove=remove, move=move, color=color,
                         remove_color=remove-color, move_color=move-color)
    return out


def labels(records):
    check(all((r['g'], r['event']) == (i//7, EVENTS[i % 7]) for i, r in enumerate(records)),
          'event order')
    y = np.asarray([r['truth'] for r in records]).reshape(24, 7, 2, 3)
    check(np.array_equal(y[:, 3:5], np.repeat(y[:, :1], 2, 1)), 'recolor truth')
    ids = np.arange(48)//2
    table = {}
    for name, start in (('remove', 1), ('move', 5)):
        event = SIDES+start
        check(np.array_equal(y[ids, event, 1-SIDES], y[ids, 0, 1-SIDES]), 'other route')
        before, after = y[ids, 0, SIDES], y[ids, event, SIDES]
        table[name] = np.char.add(np.char.add(before, '>'), after)
    return table


def summarize(signals, transitions):
    result = {}
    for m in signals['tall']:
        base, new = (signals[height][m] for height in ('tall', 'short'))
        delta = {k: new[k]-base[k] for k in base}
        result[m] = {}
        for tag, group in [('tall', base), ('short', new), ('short_minus_tall', delta)]:
            rows = {k: summary(FAMILY, v) for k, v in group.items()}
            for event, transitions_by_side in transitions.items():
                x = group[event+'_color']
                for j, length in enumerate(LENGTHS):
                    codes = transitions_by_side[:, j]
                    for code in np.unique(codes):
                        mask = codes == code
                        rows[f'{event}_{length}_{code}'] = summary(FAMILY[mask], x[mask])
            result[m][tag] = rows
    return result


def main(out, panel, short, gpu, job, pin):
    torch.set_num_threads(2)
    check(sha(panel/'audit.json') == AUDIT and len(index(panel, SHORT)) == 168, 'panel')
    audit = json.loads((panel/'audit.json').read_bytes())
    ix = index(job, C4)
    model = read(job, 'fitted.npz', ix['model'])
    transitions = labels(audit)
    features = {}
    signals = {}
    for j, (tag, folder, digest, src) in enumerate((('tall', gpu, GPU, INPUT),
                                                    ('short', short, pin, SHORT))):
        blocks, rgb = activations(folder, digest, src, audit, model, j)
        features[tag], features[tag+'_rgb'] = blocks, rgb
        signals[tag] = values(blocks, rgb)
        print('verified', tag, flush=True)
    close(features['short_rgb'], features['tall_rgb'])
    with (out/'private.npz').open('xb') as f:
        np.savez(f, **features, **transitions)
    counts = {k: {str(length): Counter(list(v[:, j])) for j, length in enumerate(LENGTHS)}
              for k, v in transitions.items()}
    save(out, 'summary.json', dict(height=HEIGHT, capture=pin, tall=GPU, source=SHORT, c4=C4,
                                   counts=counts, results=summarize(signals, transitions)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), sys.argv[6])
