"""Read-only checks of the sealed private backup. No feature extraction or training."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import read, require, verify


def audit(root):
    verify()
    for job, row in read('runs').items():
        folder = root/job/'files'
        require({p.name for p in folder.iterdir()} == set(row['hashes']), job)
        for name, expected in row['hashes'].items():
            h = sha256()
            with (folder/name).open('rb') as stream:
                for part in iter(lambda: stream.read(1048576), b''):
                    h.update(part)
            require(h.hexdigest() == expected, (job, name))

    def lines(job, name):
        return [json.loads(s) for s in (root/job/'files'/(name+'.jsonl')).read_text().splitlines()]

    with gzip.open(root/'l68trace1/files/trace.jsonl.gz') as trace:
        require(sum(1 for _ in trace) == 1074, 'trace')
    cells = lines('l68data1', 'p0')
    require(len(cells) == 1754 and len({r['k'] for r in cells}) == 1578, 'P0 aliases')
    require(len(lines('l68data1', 'p1')) == 90 and len(lines('l68data1', 'p2')) == 50, 'index')
    r = lines('l68dual2', 'rows')
    require([(i['h'], i['d']) for i in r] == list(np.ndindex((39, 34))), 'row order')
    quads = [q for q in lines('l68data1', 'paired') if q['same']]
    require(len(quads) == 21 and sum(q['supported'] for q in quads) == 13, 'quad set')
    classes = np.array([i['state'] for i in r]).reshape(39, 34)
    danger, free, contact = [classes == k for k in ('BLOCK', 'FREE', 'CONTACT')]

    def metrics(alarm):
        return [int(((~alarm) & danger).sum()), int((alarm & free).sum()), int((alarm & contact).sum())]

    old = read('l68eval1')
    with np.load(root/'l68eval1/files/snapshot.npz') as bank:
        for tag, row in old['scores'].items():
            require(metrics(bank[tag+'_alarm'][-1]) ==
                    [row[k] for k in ('missed', 'false_free', 'false_contact')], tag)
        require(not (bank['scope'][-1] & bank['I8_alarm'][-1] & bank['drop']).any(), 'withdrawals')
        prior = bank['K5_scores_positive_alarm'][-1]

    learned = read('l68trans1')
    with np.load(root/'l68trans1/files/policy.npz') as bank:
        for name, rows in learned['results'].items():
            for i, row in enumerate(rows.values()):
                alarm = bank[name][i]
                require(metrics(alarm) == [row[k] for k in ('miss', 'false', 'contact')], name)
                for key in ('quads', 'supported'):
                    eligible = [q for q in quads if key == 'quads' or q['supported']]
                    correct = sum(all(alarm[h, d] == danger[h, d] for h in (q['h'], q['k'])
                                      for d in (q['a'], q['b'])) for q in eligible)
                    require(row[key]['joint'] == correct, (key, name))
        lost = prior & danger & ~bank['conditional'][-1]
        require(lost.sum() == 22 and all(not i['drops'] for i in r if lost[i['h'], i['d']]), 'losses')
        require(sum(i['fixed'] == 'BLOCK' for i in r if lost[i['h'], i['d']]) == 19, 'fixed')
    packets = lines('l68recheck1', 'sensor')
    scores = lines('l68recheck1', 'paired_scores')
    for stage in ('first', 'both'):
        groups = defaultdict(Counter)
        for s in scores:
            p = packets[s['index']]
            key = json.dumps(p if stage == 'both' else p['first'], sort_keys=True), s['action']
            groups[key][s['danger']] += 1
        report = read('l68recheck1')['all'][stage]
        lower = sum(min(c[True], c[False]) for c in groups.values())
        zero_miss = sum(c[False] for c in groups.values() if c[True])
        require(report['min_errors'] == lower == zero_miss, stage)
    print('Private receipts, F3, paired source decisions and synthetic ambiguity verified')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
