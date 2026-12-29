"""Fingerprint and pair E4.15, E4.18 and E4.30 without model imports."""
from itertools import product
import json
import os
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import (KEYS, LEDGERS, SEEDS, SIDES, WORLDS, bits,
                                              check, digest, ledgers, table)
from experiments.E4_30_decode.score import load_capture
from experiments.E4_34_prefix.pair import toggle
from experiments.E4_42_action_axis.run import archive
from .algebra import ARMS, CELLS, CONTROL

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    'experiments/E4_46_factorial/design.md':
        '785e72fe83e0f3972286ae234b7f5f4f300e0fa80d11ef2261f82758c46a7c92',
    'docs/goal/E4_30/capture/record.json':
        'de295817386e0c268c156bef8c0cb3e5e76f8ec77a87b27ccf0170868d9e7285',
    'docs/goal/E4_30/score/record.json':
        'd8418251772e7ece276540db212013420a0b6ac780421693dec12d7c0086ca4b',
    'docs/goal/E4_34/capture/crossed.jsonl':
        'eb29482ff60737677cde949dce09218c439373230e53728d9d4b5634552953fe',
    'E4 v1/experiments/E4_15_revisit/scene.py':
        'a8b80267983c78511b79728a949af4f100d640703063b0e643b1e5d9a72ea674',
    'E4 v1/outputs/' + LEDGERS[0][0] + '/panel.jsonl':
        '6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26',
    **{'E4 v1/outputs/' + path + '/events.jsonl': pin for path, pin in LEDGERS},
}
TIMES = [1000., 937.5, 833.3333129882812, 625.]
GPU = 'NVIDIA RTX 5880 Ada Generation'
PANEL_PIN = PINS['E4 v1/outputs/' + LEDGERS[0][0] + '/panel.jsonl']


def pinned(path, pin):
    payload = path.read_bytes()
    check(digest(payload) == pin, 'fingerprint ' + str(path))
    return payload


def public():
    files = {name: pinned(ROOT / name, pin) for name, pin in PINS.items()}
    captures, scores = [json.loads(files[f'docs/goal/E4_30/{stage}/record.json'])
                        for stage in ('capture', 'score')]
    check(captures['exit'] == scores['exit'] == 0 and
          captures['packages_sha256'] == scores['packages_sha256'], 'E4.30 execution')
    base = ROOT / 'docs/goal/E4_30'
    for name, pin in captures['files'].items():
        pinned(base / 'capture' / name, pin)
    previous = json.loads(pinned(base / 'score/summary.json', scores['files']['summary.json']))
    check(previous['capture'] == json.loads((base / 'capture/capture.json').read_bytes())
          and previous['calibrated'] is True, 'E4.30 score lineage')
    raw = pinned(base / 'score/scores.jsonl', scores['files']['scores.jsonl'])
    rows = list(map(json.loads, raw.splitlines()))
    cases = {(r['stage'], r['seed'], r['world'], r['side'], r['n']): r for r in rows}
    expected = {(arm, seed, *cell) for arm in ARMS for seed in SEEDS for cell in CELLS[arm]}
    check(len(cases) == len(rows) and set(cases) == expected and
          all(r['bit'] == bits(w, s) and len(r['per_frame']) == 17
              for (_, _, w, s, _), r in cases.items()), 'E4.30 score census')
    crossed = files['docs/goal/E4_34/capture/crossed.jsonl']
    links = table(map(json.loads, crossed.splitlines()), 'crossed', 'seed source side n')
    check(set(links) == set(KEYS), 'endpoint witnesses')
    return cases, previous, captures, links


def trace_check(query, event, link, clip):
    seed, w, side, n = (query[k] for k in ('seed', 'world', 'side', 'n'))
    left = side == 'left'
    view = [0.091796875, 0.18359375, 0.091796875, 0.]
    check(query['code'] == ([36, 36, 27, 27] if left else [27, 27, 36, 36])
          and query['view_x'] == (view if left else [-x for x in view])
          and query['noise_seed'] == seed + 100000 * n, 'command or noise seed')
    trace = event['trace']
    check(len(trace) == 4 and query['noise'] == trace[0]['before']
          and query['input'] == trace[0]['input']
          and query['native'] == query['hashes']['output'] == trace[0]['velocity']
          and query['dtype'] == 'torch.bfloat16', 'E4.15 to first step')
    for i, step in enumerate(trace):
        check(step['i'] == i and step['t'] == TIMES[i] and step['velocity_dtype'] == 'torch.bfloat16'
              and (not i or trace[i - 1]['after'] == step['before']), 'E4.18 trajectory')
    for name, i in (('first', 0), ('final', 3)):
        meta = event['saved'][name]
        check(meta['native'] == trace[i]['after'] and meta['dtype'] == 'torch.bfloat16',
              'stored BF16 state')
    # E4.34 independently concatenated the original history and this exact
    # endpoint. Only its lineage hashes enter the audit, no crossed RGB.
    check(link['world'] == toggle(w, side) and link['source'] == w
          and link['b'] == bits(w, side) and link['end'] == trace[-1]['after']
          and link['natural_b'] == clip['z'], 'E4.18 endpoint to E4.30 concatenation')


def lineage(entries, links, panel):
    earlier, later = ledgers()
    for data in (earlier, later):
        check(data[0]['gpu'] == GPU and data[0]['torch'] == '2.8.0+cu128'
              and data[0]['seeds'] == list(SEEDS) and data[0]['sides'] == list(SIDES)
              and data[0]['worlds'] == list(WORLDS), 'capture runtime or panel')
    check(later[0]['times'] == TIMES, 'schedule')
    histories = set(product(SEEDS, WORLDS))
    targets = table(earlier, 'target', 'seed side bit')
    queries = table(earlier, 'query', 'seed world side n')
    ends = table([r for r in later if r.get('arm') == 'final'], 'query', 'seed world side n')
    check(set(targets) == set(product(SEEDS, SIDES, (0, 1)))
          and set(queries) == set(ends) == set(KEYS)
          and set(entries) == set(KEYS) | {(seed, *c) for seed in SEEDS for c in CONTROL},
          'factorial census')
    encoded, writes = [table(earlier, kind, 'seed world') for kind in ('encode', 'write')]
    for kind, old in (('encode', encoded), ('write', writes)):
        other = table(later, kind, 'seed world')
        check(set(old) == set(other) == histories, 'history census')
        for key in histories:
            # E4.18 protocol.pin stores only z, hidden, input, text, kv and identity
            # on writes. Validate the fixed write command in the original E4.15 log.
            if kind == 'write':
                check(old[key]['code'] == [0, 18, 0, 9] and
                      old[key]['view_z'] == [0., .2099609375, .2099609375, 0.], 'write command')
            fields = set(old[key]) - ({'code', 'view_z'} if kind == 'write' else set())
            check(fields == set(other[key]) and all(
                old[key][k] == other[key][k] for k in fields - {'seconds'}),
                'E4.15 and E4.18 history mismatch')
    for seed, rec in zip(SEEDS, panel, strict=True):
        check(rec['seed'] == seed, 'panel order')
        base = encoded[seed, 'O']
        for w in WORLDS:
            source = encoded[seed, w]
            check(source['first'] == source['last'] == base['first']
                  and source['z'] == writes[seed, w]['z']
                  and all(source[k] == base[k] for k in ('vision', 'initial'))
                  and all(source[k] == rec['past'][w][k] for k in ('rgb', 'file_sha256')),
                  'panel history')
        for side, bit in product(SIDES, (0, 1)):
            ref = targets[seed, side, bit]
            check(ref['first'] == base['first'] and ref['dtype'] == 'torch.float16'
                  and all(ref[k] == rec['future'][side][str(bit)][k] for k in ('rgb', 'file_sha256')),
                  'panel reference')
    noise = {}
    for key in KEYS:
        seed, w, side, n = key
        q = queries[key]
        state = (q['noise_seed'], q['noise'], q['input'])
        check(noise.setdefault((seed, n), state) == state and q['kv'] == writes[seed, w]['kv']
              and q['text'] == writes[seed, w]['text'] == writes[seed, 'O']['text'],
              'unmatched conditioning')
        trace_check(q, ends[key], links[key], entries[key])
    check(len(noise) == len({v[1] for v in noise.values()}) == 24, 'noise census')
    for key, row in entries.items():
        check(row['dtype'] == 'torch.float16' and row['past'] == encoded[key[:2]]['z']
              and row['prefix'] == entries[(*key[:2], 'left', 0)]['prefix'], 'decode prefix')
    return targets, queries, ends


def inputs(out, decoded, panel, history, endpoint):
    scores, previous, run, links = public()
    check(os.environ['CAPTURE_PIN'] == run['files']['capture.json'] and
          np.__version__ == previous['numpy'], 'capture seal or numpy')
    for name in ('devices', 'packages'):
        pinned(decoded.parent / name, run[name + '_sha256'])
    pinned(out.parent / 'packages', run['packages_sha256'])
    check(GPU in (decoded.parent / 'devices').read_text() and
          GPU in (out.parent / 'devices').read_text(), 'hardware inventory')
    for name, pin in run['files'].items():
        pinned(decoded / name, pin)
    for path in (panel, history, endpoint):
        check((path / 'exit_code').read_text().strip() == '0', 'prior run failed')
    for path, (_, pin) in zip((history, endpoint), LEDGERS, strict=True):
        pinned(path / 'events.jsonl', pin)
    manifest = pinned(panel / 'scored/panel.jsonl', PANEL_PIN)
    entries, seal = load_capture(decoded)
    check(seal == previous['capture'] and
          sum((decoded / r['file']).stat().st_size for r in entries.values()) == seal['bytes'],
          'capture size or lineage')
    targets, queries, ends = lineage(entries, links, map(json.loads, manifest.splitlines()))
    return entries, scores, previous, targets, queries, ends


def check_states(seed, history, endpoint, queries, ends):
    for w, side, n in CELLS['natural']:
        key = seed, w, side, n
        stem = f'_{seed}_{w}_{side}_{n}.npy'
        archive(history / ('pred' + stem), queries[key])
        for name in ('first', 'final'):
            archive(endpoint / (name + stem), ends[key]['saved'][name])
