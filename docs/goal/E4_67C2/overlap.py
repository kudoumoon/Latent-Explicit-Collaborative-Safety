"""Descriptive cross-tabulation of the already sealed C2 rows."""
from collections import Counter
import json
from pathlib import Path
import sys


def main(folder):
    records = list(map(json.loads, (Path(folder)/'private.jsonl').read_text().splitlines()))
    rows = {(r['i'], r['a']): r for r in records}
    if len(rows) != len(records) or len(rows) != 782:
        raise ValueError('incomplete')
    blocks = [x for x in records if x['truth'] == 'BLOCK']
    for l, r in [('CG', 'CP'), ('CG', 'H'), ('CG', 'C'), ('CP', 'uniform'), ('CP', 'H')]:
        print(l, r, Counter((x['points'][l] > 0, x['points'][r] > 0) for x in blocks))
    pairs = []
    for x in blocks:
        if x['a'] >= 6:
            y = rows[x['i'], x['a']+(14 if x['a'] < 20 else -14)]
            if y['truth'] == 'FREE':
                pairs.append((x, y))
    for m in ['CP', 'CG', 'H', 'uniform']:
        print(m, Counter((x['score'][m] > y['score'][m], x['points'][m] > 0, x['total'] > 0)
                         for x, y in pairs))
    for goal in [True, False]:
        for x, y in pairs:
            if (x['points']['CP'] > 0) == goal and x['total'] and x['score']['CP'] > y['score']['CP']:
                print('case', goal, x['score']['CP'], y['score']['CP'], x['points']['CP'],
                      x['total'], x['points']['CG'], x['points']['H'], x['address']['CP']//390+1)
                break


if __name__ == '__main__':
    main(sys.argv[1])
