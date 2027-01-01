"""Public M62 receipt and paired alarm checks."""
from check_reference import data, lineage, require, receipt


def main():
    p = data('survive1')
    lineage(p, address='addreffect1', owner='fullowner1', transfer='transfer1', density='density1',
            site='site1', challenge='histchallenge1', m60='lawset1', m61='marginal1')
    require(receipt('test72')['exit'] == 0 and receipt('test72')['tests'] == [652, 3062], 'suite')
    require(p['example'] == [[511, 35, 30, 35, 35, 35]] and p['support'] ==
            dict(pairs=42813, actions=622, groups=827, proven_pairs=4295, proven_actions=86),
            'population')
    table = p['panel']
    require(len(table) == 40, 'roster')
    for name, r in table.items():
        changes = r['changes']
        require(len(changes) == len({tuple(c[:2]) for c in changes}), name)
        for j, (base, key) in enumerate([([614, 131, 6], 'alerts'), ([37, 5, 5], 'original')]):
            tally = base.copy()
            for _, a, y, contact, _ in changes:
                if not j or not a:
                    tally[0 if y else 2 if contact else 1] -= 1
            require(tally == r[key], name)
    def rows(key):
        return {tuple(c[:2]) for c in table[key]['changes']}
    require(rows('full_point')-rows('full_group') == {(114, 25), (85, 28)}, 'cases')
    for arm, n in [('full', 41), ('rank_echo', 37)]:
        require(rows(arm+'_group') == rows(arm+'_action') <= rows(arm+'_point'), arm)
        s = p['shuffle'][arm]
        require([s[k] for k in ('eligible', 'altered', 'changed')] == [131, n, 0]
                and len(s['trials']) == 199 and len(set(map(tuple, s['trials']))) == 1, arm)
    require(rows('binary_group') == rows('full_group') and
            table['full_group']['no_live'] == [5, 9, 0], 'control')
    print('M62 public checks passed')


if __name__ == '__main__':
    main()
