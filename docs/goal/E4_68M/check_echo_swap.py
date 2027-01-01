"""Verify M59 public counts and interventions."""
from check_reference import data, lineage, receipt, require


def verify():
    info = data('echoswap2')
    lineage(info, address='addreffect1', bank='bundleread1', transfer='transfer1',
            density='density1', owner='fullowner1', site='site1', challenge='histchallenge1',
            pref='pathpref1')
    require(receipt('echoswap1')['exit'] == 1 and receipt('test69')['exit'] == 0 and
            receipt('test69')['commit'] == receipt('echoswap2')['commit'], 'jobs')
    for tag in ('legacy', 'stable'):
        p, coverage = info[tag], info['coverage'][tag]
        rows = p['panel']
        require(len(coverage['by_history']) == 162 and sum(q for _, _, q in
                coverage['by_history']) == rows['echo']['drops'], 'quota')
        require(rows['echo_matched'] == rows['echo'], 'matched replay')
        require(len(info['fits'][tag]) == (4 if tag == 'legacy' else 8), 'fits')
        cases = {tuple(c[:2]) for c in p['cases']}
        for key, r in rows.items():
            changes = r['changes']
            removed = [sum(i == (0 if y else 2 if t else 1) for _, _, y, t, _ in changes)
                       for i in range(3)]
            require([v+n for v, n in zip(r['alerts'], removed)] == rows['base']['alerts'], key)
            require(cases & {tuple(c[:2]) for c in changes} ==
                    {tuple(c[:2]) for c in p['cases'] if key in c[6]}, 'identity')
            if key.endswith('_matched') or key in ('small', 'votes', 'weak'):
                require(r['drops'] == rows['echo']['drops'], 'equal count')
        for method, trials in p['random'].items():
            require(len(trials) == 199, 'random repetitions')
            print(tag, method, 'lost danger', sum(d > 0 for d, _, _, _ in trials),
                  'no loss and at least eight', sum(d == 0 and f+c >= 8 for d, f, c, _ in trials))
        print(tag, 'cases', sorted(cases), 'unchanged under all strata',
              sum(c[-1] == 199 for c in p['cases']))
    require(info['legacy']['panel']['echo']['changes'] ==
            data('pathpref1')['panel']['echo_raw']['changes'], 'M58 changes')


if __name__ == '__main__':
    verify()
