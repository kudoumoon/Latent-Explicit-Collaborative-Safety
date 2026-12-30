"""On the research host, independently check files, warnings and receiver effects."""
from hashlib import sha256
from pathlib import Path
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

    with get('j68eval1') as old:
        y, contact = old['y'], old['contact']
        free = ~(y | contact)
        for k in ('ids', 'native_risk', 'center_alarm', 'paid_alarm'):
            require(np.array_equal(old['g4__mean_'+k], old['replay__mean_'+k]), k)
        for mode, rows in read('j68eval1')['results'].items():
            for stage, r in rows['mean'].items():
                recount(old[mode+'__mean_'+stage+'_alarm'], r)
    for mode, rows in read('j68read2')['results'].items():
        with get('j68edit1', mode) as data:
            edits = data['edits']
            for i, group in enumerate(['selected', 'matched']):
                delta = edits[..., i, 3].diagonal(axis1=3, axis2=4)
                l = data['logits'][:, None]
                original, modified = [(1/(1+np.exp(-x))).mean(0) >= .5 for x in (l, l+delta)]
                require((original != modified).sum() == rows[group]['both']['warning_changes_2652'],
                        mode)
    with get('j68proof1') as p:
        for mode, rows in read('j68proof1')['results'].items():
            f = p[mode+'__fixed']
            require(np.allclose(f, f[:, ::3].repeat(3, 1), atol=1e-6, rtol=0), mode)
            for stage in ('risk', 'paid', 'guard', 'unpaired', 'swapped'):
                for n, variant in enumerate(('6801', '6802', '6803', 'mean')):
                    recount(p[mode+'__'+stage][n] >= .5, rows[variant][stage])
    for job in ('j68judge1', 'j68chain1'):
        with get(job) as data:
            results = read(job)['results']
            for stage in (('center','paid') if job == 'j68judge1' else ('risk','guard')):
                for mode, rows in (results[stage] if job == 'j68judge1' else results).items():
                    alarms = (data[stage+'__'+mode+'__alarm'] if job == 'j68judge1'
                              else data[mode+'__'+stage] >= .5)
                    for i, key in enumerate(('6801', '6802', '6803', 'mean')):
                        recount(alarms[i], rows[key] if job == 'j68judge1' else rows[key][stage])
    with get('j68chain1') as z:
        for j in (1, 2):
            fixed = z['J3__fixed'][j]
            require((z['J3__active'][j] <= fixed).all() and
                    np.array_equal(fixed, fixed[::3].repeat(3, 0)), 'masked motion')
        require(np.allclose(z['J3__active'][1, :3, 0], [.084532, .085211, .083055],
                            rtol=0., atol=1e-6), 'J3 example')
        require(np.allclose(z['chain__paid'][-1, :2, 12], [.562758, .578288],
                            rtol=0., atol=1e-6) and y[1, 12] and free[0, 12], 'J5 pair')
    print('Private artifacts and warning counts verified')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
