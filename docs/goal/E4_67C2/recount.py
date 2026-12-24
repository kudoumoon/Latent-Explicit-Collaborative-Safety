"""Public consistency checks. Optional private run for paired recount."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def verify(ok):
    if not ok:
        raise ValueError("inconsistent C2 result")


def main(folder=None):
    base = Path(__file__).parent
    payload = (base/'summary.json').read_bytes()
    with (base/'runs.csv').open() as f:
        rows = list(csv.DictReader(f))
    verify([r['evidence_sha256'] for r in rows if r['evidence'] == 'summary.json'] ==
           [hashlib.sha256(payload).hexdigest()])
    doc = json.loads(payload)
    counts, metrics = doc['counts'], doc['metrics']
    verify(sum(counts[k]['n'] for k in ('BLOCK', 'FREE', 'CONTACT', 'STOP')) == 23*34)
    verify(counts['STOP']['n'] == 23 and metrics['F1']['n'] == 4)
    for label in ('BLOCK', 'FREE', 'CONTACT', 'STOP'):
        t = metrics[label]
        verify(t['n'] == counts[label]['n'])
        for method, r in t['by_method'].items():
            verify(0 <= r['total'] <= counts[label]['supported'])
            verify(math.isclose(t['by_method']['CP']['macro']-r['macro'], r['cp_delta'],
                                abs_tol=1e-12))
    for method, r in metrics['BLOCK']['by_method'].items():
        print(method, int(r['total']), round(r['macro'], 6))
    if folder:
        b = Path(folder)
        verify((b/'summary.json').read_bytes() == payload)
        detail = json.loads((b/'metrics.json').read_bytes())
        records = list(map(json.loads, (b/'private.jsonl').read_text().splitlines()))
        verify(len({(r['i'], r['a']) for r in records}) == len(records) == 782)
        for key, t in metrics.items():
            verify(len(detail[key]) == t['n'])
            for method, r in t['by_method'].items():
                groups = defaultdict(list)
                for item in detail[key]:
                    groups[item['group']].append(item['value'][method])
                verify(len(groups) == t['groups'])
                macro = sum(sum(g)/len(g) for g in groups.values())/len(groups)
                verify(math.isclose(macro, r['macro'], abs_tol=1e-12))
                if key in counts and key != 'mirror':
                    verify(sum(x['points'][method] > 0 for x in records if x['truth'] == key)
                           == r['total'])


if __name__ == '__main__':
    main(*sys.argv[1:])
