"""Post hoc check of untouched slots in the archived E4.01 states, CPU only."""
import csv
import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch


def slots(root):
    if (root / 'exit_code').read_text().strip() != '0':
        raise ValueError('Incomplete run')
    rows = [json.loads(s) for s in (root / 'events.jsonl').read_text().splitlines()]
    ref, repeat, probe = [r for r in rows if r.get('chunk') == 1 and r['arm'] != 'plain']
    if not (ref['history'] == [0, 1, 2, 3] and probe['history'] == [0, 2, 1, 3]
            and repeat['hidden'] == ref['hidden']
            and all(ref[k] == probe[k] for k in ['action', 'view', 'noise'])):
        raise ValueError('Unmatched inputs or unstable capture')
    original = load_file(root / 'k1_read.safetensors', device='cpu')
    altered = load_file(root / 'k1_swapped.safetensors', device='cpu')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['phase', 'block', 'slot', 'directly_swapped', 'relative_l2', 'max_abs'])
    for phase in ['write', 'query']:
        for layer in rows[0]['layers']:
            name = f'{phase}_{layer}'
            for t in range(4):
                a = original[name][0, t].double()
                b = altered[name][0, t].double()
                delta = b - a
                ratio = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(a)
                if not torch.isfinite(ratio):
                    raise ValueError((name, t))
                writer.writerow([phase, layer, t, int(phase == 'write' and t in (1, 2)),
                                 ratio.item(), delta.abs().max().item()])


if __name__ == '__main__':
    slots(Path(sys.argv[1]))
