"""Post-hoc intersections in sealed records. No new predictions or decision thresholds."""
from collections import Counter
import json
from pathlib import Path
import sys


def recount(v11, temporal):
    records, methods = v11['records'], v11['methods']['top']
    overlap, temporal_cases = Counter(unique_over_previous=0), {}
    for r in records:
        if r['label'] != 'BLOCK':
            continue
        hit = dict(zip(methods, r['top'], strict=True))
        if hit['full'] and not any(hit[m] for m in ('c4', 'cg', 'relation', 'unpaired')):
            overlap['unique_over_previous'] += 1
        if hit['full'] and not any(hit[m] for m in ('c4', 'cg', 'relation')):
            overlap['unique_over_three'] += 1
            overlap['also_binary'] += hit['binary']
        if hit['full'] != hit['c4']:
            tag = 'gain' if hit['full'] else 'loss'
            overlap[tag] += 1
            overlap[tag+'_original'] += int(r['j'] == 0)
            overlap[tag+'_silent'] += int(not r['alarm'])
            overlap[tag+'_binary_hit'] += hit['binary']
        overlap['c4_and_full'] += int(hit['c4'] and hit['full'])
        overlap['c4_or_full'] += int(hit['c4'] or hit['full'])
        overlap['c4_or_cg'] += int(hit['c4'] or hit['cg'])
    for name, e in [('static', 0), ('remove', 1), ('color', 3), ('move', 5)]:
        counts = Counter()
        for g in range(24):
            for side in range(2):
                row = temporal[7*g+e+(side if e else 0)][3*side+2]
                assert row['old'] and row['x'] is not None
                counts['all'] += 1
                counts['still_supported'] += int(row['new'] > 0)
                counts['whole_supported'] += int(row['whole'] > 0)
                for method in ('full', 'binary', 'c4'):
                    if row['x']['delta'][method] > 0:
                        counts[method+'_drops'] += 1
                        counts[method+'_drops_still_supported'] += int(row['new'] > 0)
        temporal_cases[name] = counts
    return dict(v11=overlap, temporal_at_08=temporal_cases)


if __name__ == '__main__':
    print(json.dumps(recount(*(json.loads(Path(f).read_bytes()) for f in sys.argv[1:])),
                     indent=2, sort_keys=True))
