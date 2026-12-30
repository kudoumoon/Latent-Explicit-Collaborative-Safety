"""On the research host, independently check files, warning policies and packet contents."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import read, require, verify


def audit(base):
    verify()
    for job, row in read('runs').items():
        folder = base/job/'files'
        require({p.name for p in folder.iterdir()} == set(row['hashes']), job)
        for name, expected in row['hashes'].items():
            with (folder/name).open('rb') as stream:
                h = sha256()
                for part in iter(lambda: stream.read(1048576), b''):
                    h.update(part)
            require(h.hexdigest() == expected, (job, name))

    def get(job, name='private'):
        return np.load(base/job/'files'/(name+'.npz'), allow_pickle=False)

    def recount(alarm, reported):
        require([int(x.sum()) for x in (y & ~alarm, free & alarm, contact & alarm)] ==
                [reported[k] for k in ('missed', 'false_free', 'false_contact')], 'warning counts')

    with get('k68audit1', 'truth') as data:
        z = dict(data)
    y, contact = z['fixed'] | z['active'], z['contact']
    free = ~(y | contact)
    require([x.sum() for x in (y, contact, z['fixed'], z['active'], z['focus'], z['avail'])] ==
            [345,4,291,96,143,78], 'denominators')
    for job in ('k68audit1','k68final1','k68dispute1'):
        with get(job, 'alarms' if job == 'k68audit1' else 'snapshot') as data:
            for name, scores in read(job)['scores'].items():
                predictions = data[name+'_alarm']
                risks = data[name+'_risk']
                for i, seed in enumerate(('6801','6802','6803','mean')):
                    row = scores[seed]
                    alarm = predictions[i]
                    recount(alarm, row)
                    require(abs(np.mean((risks[i]-y)**2)-row['brier']) < 1.e-10,
                            (job, name, seed, 'brier'))
                    if 'active' in row:
                        require((z['avail'] & alarm & (z['rank_g4'] > 0)).sum() ==
                                row['active']['joint4'], (job, name, seed, 'joint'))
    with get('k68dispute1', 'snapshot') as data:
        v = dict(data)
    for mode in ('source','geo','roll','sever'):
        require(np.array_equal(v['scores_positive_alarm'], v[mode+'_positive_alarm']), mode)
    reference = v['I8_alarm'][-1]
    plus = v['scores_positive_alarm'][-1]
    keys = {(12,18),(13,18),(14,18),(24,3),(25,3),(26,3),(24,25)}
    require(set(zip(*np.where(plus & ~reference))) == keys and not (reference & ~plus).any()
            and not ((plus & ~reference) & (~z['fixed'] | z['active'] | z['focus'])).any(),
            'non-regression and cohort')
    require(y[34,0] and z['active'][34,0] and z['rank_g4'][34,0] == 1 and
            reference[34,0] and not v['source_signed_alarm'][-1,34,0] and plus[34,0],
            'first choice evidence did not protect an existing warning')
    require(free[0,12] and y[1,12] and not plus[:2,12].any() and
            (v['partner'][-1,:2,12] >= .5).all(), 'same action reversal')
    with get('k68audit1', 'alarms') as a:
        paid = a['linked_alarm'][-1]
        require(set(zip(*np.where(a['linked_pre_alarm'][-1] != paid))) ==
                {(7,0), (28,0), (28,5)} and not (a['max_alarm'][-1] & ~paid).any(),
                'paid changes and maximum')
        require(np.array_equal(paid, a['frozen_alarm'][-1]), 'nomination tilt')
    with get('k68audit1','locations') as data, get('k68final1','snapshot') as s:
        before, state = dict(data), dict(s)
    seen = set()
    with gzip.open(base/'k68packet1'/'files'/'packets.jsonl.gz') as fp:
        for raw in fp:
            row = json.loads(raw)
            h, d = key = row['history'], row['dispatch']
            require(0 <= h < 39 and 0 <= d < 34 and key not in seen, 'key')
            seen.add(key)
            fc = row['forecast']
            require(fc['original'] == reference[key] and fc['warning'] == plus[key]
                    and fc['supplemental'] == (key in keys)
                    and fc['eligible'] == (v['scope'][-1][key] and not reference[key])
                    and fc['protected'] == v['floor'][-1][key], key)
            require(abs(fc['k2']-v['partner'][-1][key]) < 1.e-6 and
                    abs(fc['i8']-v['I8_risk'][-1][key]) < 1.e-9, key)
            if fc['eligible']:
                require(abs(fc['conditional']-v['scores_positive_risk'][-1][key]) < 1.e-6, key)
            else:
                require(fc['conditional'] is None, key)
            require([n['address'] for n in row['nominations']] == row['storage']['direct'], key)
            require(len(row['storage']) == 24, key)
            for item, value in row['storage'].items():
                ref = state[item] if item.endswith('_withdrawn') else before['G4_'+item]
                require(np.array_equal(value, ref[h,d]), (key,item))
            for ticket in row['tickets']:
                changed = np.asarray(ticket['before'])
                changed[:, :2] &= ~np.asarray(ticket['drop'])
                require(np.array_equal(changed, ticket['after']), (key, 'withdrawal'))
    require(len(seen) == 1326, 'all queries')
    print('Private hashes, warning counts, protected scope and 1326 packets verified')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
