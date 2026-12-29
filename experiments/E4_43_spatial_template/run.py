"""Offline evaluation of all sealed E4.30 and E4.34 clips. No model imports."""
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_29_increment.run import (KEYS, LEDGERS, SEEDS, SIDES, WORLDS, bits, check,
                                              digest, ledgers, table)
from experiments.E4_30_decode.score import (PEAK, credit, load_capture, load_video, references,
                                            template)
from experiments.E4_34_prefix.score import bootstrap, crossed, estimate
from .metrics import EPS, TERMS, ResidualBank, Template, check_closure, residual
from .stats import FACTORS, evaluate, group_key, ordered

PUBLIC = Path(__file__).resolve().parents[2] / 'docs' / 'goal'
PINS = {
    'E4_30/capture/capture.json': '20d8a6fe661f2a8ae08ef00e3f91eb42cb2bfb254af14e713d50a3242eab556d',
    'E4_34/capture/capture.json': '1504bb1528be37e1ad977893deca3c8e278850a23f5b5cb4dd3c97e577ecb2a4',
    'E4_30/score/scores.jsonl': 'a5262213529faf43cd349d30ec6ae0fe35194b5bc2cbae8ddcc76514bc822b5a',
    'E4_34/score/groups.jsonl': '48b70e9b9d9fb9c3c2ddb274abbf1dbcf3117fba3a36028413ac68758eeee427',
}
BUDGET = 200 * 2**20


def frozen_rows(path, fields):
    raw = (PUBLIC / path).read_bytes()
    check(digest(raw) == PINS[path], 'frozen ledger ' + path)
    rows = list(map(json.loads, raw.splitlines()))
    mapping = {tuple(r[k] for k in fields.split()): r for r in rows}
    check(len(rows) == len(mapping), 'duplicate score')
    return mapping


def sources(natural, changed):
    for folder, name, env in ((natural, 'E4_30', 'CAPTURE_PIN'), (changed, 'E4_34', 'CROSS_PIN')):
        path = name + '/capture/capture.json'
        check(digest((PUBLIC / path).read_bytes()) == os.environ[env] == PINS[path], 'capture pin')
        record = json.loads((PUBLIC / name / 'capture' / 'record.json').read_bytes())
        check(record['exit'] == 0 and record['files']['capture.json'] == PINS[path], 'capture record')
        for file in ('events.jsonl', 'capture.json'):
            check(digest((folder / file).read_bytes()) == record['files'][file], 'capture ' + file)
        for file in ('packages', 'devices'):
            check(digest((folder.parent / file).read_bytes()) == record[file + '_sha256'], file)
        check('NVIDIA RTX 5880 Ada Generation' in (folder.parent / 'devices').read_text(), 'capture GPU')
    check((natural.parent / 'packages').read_bytes() == (changed.parent / 'packages').read_bytes(),
          'capture dependencies')
    entries, pins = load_capture(natural)
    alternate, cross = crossed(changed, entries)
    past, later = ledgers()
    encoded = table(past, 'encode', 'seed world')
    targets = table(past, 'target', 'seed side bit')
    final = table([r for r in later if r.get('arm') == 'final'], 'query', 'seed world side n')
    check(set(final) == set(KEYS) and len(encoded) == len(targets) == 48, 'input census')
    for key, row in entries.items():
        check(row['dtype'] == 'torch.float16' and row['past'] == encoded[key[:2]]['z'], 'prefix')
    for (seed, _, side, n), row in alternate.items():
        f = final[seed, row['source'], side, n]
        check(len(f['trace']) == 4 and row['end'] == f['saved']['final']['native']
              == f['trace'][-1]['after'], 'crossed endpoint')
    scores = frozen_rows('E4_30/score/scores.jsonl', 'stage seed world side n')
    groups = frozen_rows('E4_34/score/groups.jsonl', 'seed side opposite n')
    check(len(scores) == 384 and len(groups) == 96, 'legacy census')
    return entries, alternate, targets, scores, groups, dict(natural=pins, crossed=cross)


def worlds(side, opposite):
    other = SIDES[1 - SIDES.index(side)]
    pair = [w for w in WORLDS if bits(w, other) == opposite]
    check([bits(w, side) for w in pair] == [0, 1], 'historical bits')
    return pair


def contrasts(grid):
    """First two axes index prefix and terminal source. Last axis holds measurements."""
    d0, d1 = grid[0, 1] - grid[0, 0], grid[1, 1] - grid[1, 0]
    v0, v1 = grid[1, 0] - grid[0, 0], grid[1, 1] - grid[0, 1]
    return dict(d0=d0, d1=d1, v0=v0, v1=v1, d=(d0 + d1) / 2, v=(v0 + v1) / 2,
                natural=grid[1, 1] - grid[0, 0], interaction=d1 - d0)


def combine(group, cells, original=None):
    """Keep measured inner-product numerators separate from legacy MSE differences."""
    stage = group['stage']
    keys = list(product((0, 1), repeat=2)) if stage == 'model' else [(0, 0), (1, 1)]
    check([(r['a'], r['b']) for r in cells] == keys and len({r['N'] for r in cells}) == 1,
          'cell census')
    n = cells[0]['N']
    p = np.array([r['terms']['p'] for r in cells])

    def differences(x):
        if stage == 'model':
            return contrasts(x.reshape(2, 2, -1))
        return {stage: x[1] - x[0]}

    results = {}
    for quantity in ('terms', 'numerator'):
        x = np.array([[r[quantity][k] for k in TERMS] for r in cells])
        results[quantity] = {e: dict(zip(TERMS, v.tolist(), strict=True))
                             for e, v in differences(x).items()}
    for effect, terms in results['terms'].items():
        check_closure(terms)
        check(all(abs(results['numerator'][effect][k] / n - terms[k]) <= EPS for k in TERMS),
              'contrast numerator')
    if stage == 'model':
        p = p.reshape(2, 2)
        old = estimate(p)
        check(p.tolist() == original['matrix'] and all(old[k] == original[k] for k in old),
              'E4.34 cell or effect drift')
        check(all(results['terms'][k]['p'] == old[k] for k in FACTORS), 'legacy subtraction')
        t = results['terms']
        for k in TERMS:
            check(abs(t['d'][k] + t['v'][k] - t['natural'][k]) <= EPS
                  and abs(t['interaction'][k] - t['v1'][k] + t['v0'][k]) <= EPS,
                  'factorial identity')
    projections = differences(np.array([c.pop('projection') for c in cells]))
    projection = {k: v for k, v in projections.items() if k in ('d', 'v', 'natural', stage)}
    return dict(**group, N=n, p=p.tolist(), projection=projection, **results)


def build_bank(panel, targets, side):
    specs = []
    for seed in SEEDS:
        mask, a, b = template(references(panel, targets, seed, side))
        specs.append((mask, residual(mask, b - a)))
    return ResidualBank(specs)


def score_cell(group, a, b, pair, peak, design, bank, old_scores):
    seed, side, _, n = group_key(group)
    stage = group['stage']
    source = ('natural' if a == b else 'crossed') if stage == 'model' else stage
    measured = design.measure(peak)
    p = measured['terms']['p']
    accuracy = credit(p * (2 * b - 1))
    if source != 'crossed':
        old = old_scores[source, seed, pair[b], side, n]
        check(old['bit'] == b and old['accuracy'] == accuracy and old['p'] == p
              and old['pixels'] * 3 == measured['N'], 'E4.30 score drift')
    return dict(**group, a=a, b=b, prefix=pair[a], terminal=pair[b], source=source,
                accuracy=accuracy, projection=bank.numerators(peak), **measured)


def classify(cells):
    rows = []
    for source in ('natural', 'crossed', 'roundtrip', 'current'):
        for bit in (0, 1):
            x = [c['accuracy'] for c in cells if c['source'] == source and c['b'] == bit]
            check(len(x) == (96 if source in ('natural', 'crossed') else 48), 'bit coverage')
            rows.append(dict(source=source, bit=bit, n=len(x), accuracy=float(np.mean(x)),
                             wins=x.count(1.), ties=x.count(.5), losses=x.count(0.)))
    return rows


def save(root, files):
    total = 0
    for name, data in files.items():
        if name.endswith('.jsonl'):
            raw = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in data)
        else:
            raw = json.dumps(data, allow_nan=False, indent=2) + '\n'
        payload = raw.encode()
        total += len(payload)
        check(total <= BUDGET, '200 MiB disk limit')
        with (root / name).open('xb') as out:
            out.write(payload)
    print('saved bytes', total, flush=True)


def main():
    start = time.monotonic()
    root = Path(os.environ['E4_OUT'])
    check(not any(root.iterdir()), 'expected fresh output')
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '' and all(
        os.environ[k] == '1' for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')),
        'expected single-thread CPU')
    natural, changed, panel = (Path(os.environ[k]) for k in ('DECODED', 'CROSSED', 'PANEL'))
    entries, alternate, targets, scores, original, capture = sources(natural, changed)
    templates, cells, groups, controls = [], [], [], []
    for side in SIDES:
        bank = build_bank(panel, targets, side)
        for seed in SEEDS:
            refs = references(panel, targets, seed, side)
            design = Template.build(*template(refs))
            check(design.metadata['N'] == bank.n[SEEDS.index(seed)], 'bank denominator')
            templates.append(dict(seed=seed, side=side, **design.metadata))
            current = np.broadcast_to(refs[0][0].astype(float) / 255, (*design.mask.shape, 3))
            for opposite in (0, 1):
                pair = worlds(side, opposite)
                for stage, n in (('model', 0), ('model', 1), ('roundtrip', None), ('current', None)):
                    group = dict(stage=stage, seed=seed, side=side, opposite=opposite, n=n)
                    part = []
                    for a, b in product((0, 1), repeat=2):
                        if stage != 'model' and a != b:
                            continue
                        key = seed, pair[a], side, n
                        if stage == 'current':
                            peak = current
                        elif a == b:
                            peak = load_video(natural, entries[key])[PEAK]
                        else:
                            check(alternate[key]['source'] == pair[b], 'crossed source')
                            peak = load_video(changed, alternate[key])[PEAK]
                        part.append(score_cell(group, a, b, pair, peak, design, bank, scores))
                        del peak
                    if stage == 'model':
                        groups.append(combine(group, part, original[group_key(group)]))
                    else:
                        controls.append(combine(group, part))
                    cells.extend(part)
            print(seed, side, len(groups), len(controls), flush=True)
            del design, refs
        del bank
    check((len(cells), len(groups), len(controls), len(templates)) == (576, 96, 96, 24), 'quota')
    accuracy = classify(cells)
    rt = float(np.mean([x['accuracy'] for x in accuracy if x['source'] == 'roundtrip']))
    decision, stats, cross = evaluate(groups, controls, rt)
    legacy = [dict(seed=r['seed'], **estimate(np.array(r['p']))) for r in ordered(groups, 'model')]
    negatives = [group_key(g) for g in groups if g['terms']['d']['p'] <= 0]
    check(set(negatives) == {k for k, r in original.items() if r['d'] <= 0}
          and len(cross) == 384, 'legacy directions and cross counts')
    summary = dict(**decision, accuracy=accuracy, original_434=bootstrap(legacy),
                   original_d_nonpositive=negatives, captures=capture, ledgers=LEDGERS,
                   frozen=PINS, numpy=np.__version__, epsilon=EPS, seconds=time.monotonic() - start)
    save(root, {'templates.jsonl': templates, 'cells.jsonl': cells, 'groups.jsonl': groups,
                'controls.jsonl': controls, 'cross.jsonl': cross, 'stats.jsonl': stats,
                'summary.json': summary})


if __name__ == '__main__':
    main()
