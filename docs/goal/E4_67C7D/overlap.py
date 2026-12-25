"""Post-hoc counts from sealed scoring rows. No model fitting, inference or new thresholds."""
from collections import Counter
import json
from pathlib import Path
import sys


def counts(data):
    methods = data['methods']['top']
    r, c, g, s, m = [methods.index(k) for k in ('relation', 'c4', 'geometry', 'shift', 'slot')]
    overlap, diff, witness = Counter(), Counter(), []
    for row in data['records']:
        if row['label'] != 'BLOCK':
            continue
        h, a = row['hit'], row['alarm']
        overlap[f'{h[c]}{h[g]}{h[r]}'] += 1
        old = bool(a[c] or h[c])
        new = bool(a[r] or h[r])
        if old != new:
            diff['new' if new else 'lost'] += 1
            if new and row['witness']:
                diff['new_hit_also_geometry'] += int(h[r] and h[g])
            if new and not row['witness']:
                diff['new_missing'] += 1
                diff['new_missing_alarm_also_shift_and_slot'] += int(a[r] and a[s] and a[m])
                witness.append(row['cond'][r])
    lost = Counter(g for g, _, _, v in data['rows']['rank'] if v[c] > v[r])
    return dict(order='c4 geometry relation', hit=overlap, change=diff,
                range_conditional_support=[min(witness), max(witness)] if witness else None,
                rank_lost_per_affected_group=sorted(lost.values()))


if __name__ == '__main__':
    print(json.dumps(counts(json.loads(Path(sys.argv[1]).read_bytes())), indent=2, sort_keys=True))
