"""Read just the sealed native tail, never the projected state."""
from pathlib import Path
import json
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.run import check, sha
from experiments.E4_67C3_views.model import inputs
from experiments.E4_67CR_inventory.extract import PINS
from experiments.E4_52_history_binding.run import tensor_sha


def main(out, feat, geom, fit, pilot, rest):
    fi, gi, _, _, dev = inputs(feat, geom, fit)
    receipts = {}
    for base, pin in zip((pilot, rest), PINS, strict=True):
        check(sha(base/'done.json') == pin, 'receipt')
        for k, digest in json.loads((base/'done.json').read_bytes())['records'].items():
            i = f'{int(k):03d}'
            if i not in dev:
                continue
            meta = base/(i+'.json')
            check(i not in receipts and sha(meta) == digest, 'meta')
            m = json.loads(meta.read_bytes())
            p = base/(i+'.pt')
            check(m['source'] == gi[i]['source'] and m['sha'] == fi[i]['pin']
                  and p.stat().st_size == m['bytes'], 'same history')
            x = torch.load(p, map_location='cpu', mmap=True, weights_only=True)
            h = x['blocks'][33]['hidden'][-6240:].clone().reshape(4, 30, 52, 2048)
            check(h.dtype == torch.bfloat16 and tensor_sha(h) == m['tail'], 'native BF16')
            with (out/(i+'.pt')).open('xb') as stream:
                torch.save(h, stream)
            receipts[i] = dict(tail=m['tail'], source=m['source'])
            print('verified', len(receipts), flush=True)
    check(set(receipts) == set(dev), 'completeness')
    (out/'index.json').write_text(json.dumps(receipts))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
