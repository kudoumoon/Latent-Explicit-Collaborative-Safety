"""Produce public sufficient statistics, no episode, group or candidate identities."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def extract(data):
    tables = {}
    for key in ('BLOCK', 'FREE', 'CONTACT', 'top', 'linked', 'corroborated', 'rank',
                'exclusive', 'common_top', 'brier'):
        counts = defaultdict(list)
        for g, _, _, v in data['rows'][key]:
            counts[g].append([v[26], v[0], sum(v[1:26])/25])
        tables[key] = sorted([[len(u), *map(sum, zip(*u))] for u in counts.values()])
    common = defaultdict(list)
    for row in data['common']:
        common[row['g']].append([row['value'], row['win']])
    strata = Counter()
    for row in data['cases']:
        if row['label'] != 'BLOCK' or not row['l'] < 0 <= row['f']:
            continue
        strata[(row['s'], row['ah'], row['fh'],
                int(row['only'] >= 0) if 'only' in row else -1,
                int(row['without'] >= 0) if 'without' in row else -1,
                int(row['ctrl'] >= 0) if 'ctrl' in row else -1)] += 1
    return dict(columns=['n', 'axis_sum', 'full_sum', 'shift_mean_sum'], metrics=tables,
                common_columns=['direction', 'win'], common=sorted(map(sorted, common.values())),
                new_columns=['supported', 'axis_hit', 'full_hit', 'only_alarm',
                             'without_alarm', 'control_alarm', 'n'],
                new_block=sorted([*key, n] for key, n in strata.items()))


if __name__ == '__main__':
    print(json.dumps(extract(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))
