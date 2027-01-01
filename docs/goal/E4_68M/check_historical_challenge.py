"""Validate the M57 public tables and changes without private arrays."""
from check_reference import data, lineage, receipt, require


def verify():
    p = data('histchallenge1')
    lineage(p, address='addreffect1', bank='bundleread1', m55='stillref1',
            transfer='transfer1', density='density1', owner='fullowner1')
    require(receipt('test66')['exit'] == 0 and receipt('test66')['commit'] ==
            receipt('histchallenge1')['commit'], 'regression')
    base = p['panels']['base']['rows']
    require(p['replies'] == p['site_count']*72 and p['unassigned'] == 0, 'coverage')
    require(all(sum(q) == p['replies'] for q in p['reply_counts']), 'clock')
    for mode, row in p['panels'].items():
        changes = row['changes']
        require(len(changes) == len({tuple(c[:2]) for c in changes}), 'duplicate')
        for key, sub in row['rows'].items():
            require(sub['total'] == base[key]['total'] and
                    [a+b for a, b in zip(sub['alerts'], sub['removed'])] ==
                    base[key]['alerts'], key)
        for sub in ('all', 'original', 'extra'):
            for k in range(3):
                val = row['rows']['all_'+sub]['removed'][k]
                require(val == sum(row['rows'][g+'_'+sub]['removed'][k]
                                   for g in ('remote', 'f3', 'linked_extra')), 'partition')
                require(val == sum(1 for _, a, y, t, _ in changes
                                   if sub in ('all', 'original' if a == 0 else 'extra')
                                   and k == (0 if y else 2 if t else 1)), 'changes')
        print(mode, row['sites'], row['actions'], row['rows']['all_all']['removed'],
              'after removing each affected component',
              {i:sum(c[-1] != i for c in changes) for i in sorted({r[-1] for r in changes})})
    require(p['case13']['protected'] == 0 and 'joint' in p['case13']['alarms'], '13/0')


if __name__ == '__main__':
    verify()
