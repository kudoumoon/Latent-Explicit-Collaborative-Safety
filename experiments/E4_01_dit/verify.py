"""Recompute paired comparisons from unpooled private tensors without loading the model."""
import hashlib
import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(path):
    check((path / 'exit_code').read_text().strip() == '0', 'not a completed run')
    events = [json.loads(line) for line in (path / 'events.jsonl').read_text().splitlines()]
    check(events[-1]['complete'], 'missing end marker')
    layers = [0, 13, 27, 33, 40, 53]
    check(events[0]['layers'] == layers and events[0]['seed'] == 401, 'protocol')
    runs = [r for r in events if 'arm' in r]
    expected = [(0, 'plain'), (0, 'read'), (1, 'plain'), (1, 'read'), (1, 'repeat'), (1, 'swapped')]
    check([(r['chunk'], r['arm']) for r in runs] == expected, 'incomplete arms')
    for k in (0, 1):
        group = [r for r in runs if r['chunk'] == k]
        for row in group:
            history = [0, 2, 1, 3] if row['arm'] == 'swapped' else list(range(4*k))
            check(row['history'] == history and row['history_end_frame'] == 12*k, 'history')
            check(len(row['kv']) == 108*k, 'KV count')
            for key in ('view', 'action', 'noise'):
                check(row[key] == group[0][key], key)
            if row['arm'] != 'swapped':
                for key in ('kv', 'prediction'):
                    check(row[key] == group[0][key], key)
            if row['arm'] == 'plain':
                check(not row['hidden'], 'plain hooks')
            elif row['arm'] == 'repeat':
                check(row['hidden'] == group[1]['hidden'], 'repeat mismatch')
    tensors = {}
    for k, arm in [(0, 'read'), (1, 'read'), (1, 'swapped')]:
        row = runs[expected.index((k, arm))]
        values = load_file(path / f'k{k}_{arm}.safetensors', device='cpu')
        names = {f'{kind}_{i}' for kind in (('write', 'query') if k else ('query',)) for i in layers}
        check(names == set(values) == set(row['hidden']), 'tensor inventory')
        for key, v in values.items():
            check(v.shape == (1, 4, 30, 52, 2048) and v.dtype == torch.bfloat16, key)
            check(torch.isfinite(v).all(), 'nonfinite tensor')
            check(hashlib.sha256(v.view(torch.uint8).numpy()).hexdigest() == row['hidden'][key], key)
        tensors[k, arm] = values
    result = {}
    for key, ref in tensors[1, 'read'].items():
        a, b = ref.double(), tensors[1, 'swapped'][key].double()
        result[key] = ((a - b).square().sum() / a.square().sum()).sqrt().item()
        check(abs(result[key] - events[-2]['relative_change'][key]) <= 1e-10, key)
    return dict(verified_tensors=sum(map(len, tensors.values())), relative_change=result,
                prediction_changed=runs[-1]['prediction'] != runs[3]['prediction'],
                matched_kv=sum(x == y for x, y in zip(runs[3]['kv'], runs[2]['kv'])),
                matched_predictions=sum(runs[i]['prediction'] == runs[i+1]['prediction'] for i in [0, 2]),
                matched_repeat=len(runs[4]['hidden']))


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])), indent=2, allow_nan=False))
