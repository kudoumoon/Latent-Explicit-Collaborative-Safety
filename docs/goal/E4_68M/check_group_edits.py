"""Check the M51 scope rule against M50 and M46 public evidence."""
from check_reference import data, lineage, require


def main():
    p, m, old = data('bundleedit1'), data('bundlescore1'), data('combscore1')
    lineage(p, bank='bundleread1', fit='bundlefit1', review='combined1', owner='fullowner1',
            model='pipeline1', swaps='conswap1', site='site1')
    panels = p['panels']
    require(len(p['attribution']) == 18, 'method count')
    for name, result in p['attribution'].items():
        arm = name.split('_')[0]
        scope, union, post = [panels[k] for k in (name+'_scope', name+'_union', arm+'_post')]
        for pop in ('all', 'remote', 'f3'):
            for part in ('all', 'original'):
                ref = old['panels'][pop][part]['methods'][arm+'_mirror_post']
                require(post[pop][part]['alerts'] == [ref[k] for k in ('hit','false_free','false_contact')],
                        'M46 identity')
                change = scope[pop][part]
                require(change['lost'] == [0]*3 and all(x <= y for x,y in
                        zip(change['alerts'], union[pop][part]['alerts'])), 'scope')
                if pop != 'f3':
                    added = m['changes'][name+'__'+arm+'_native']['result'][pop+'_'+part]['gained']
                    require(change['added'] == [added[k] for k in ('danger','free','contact')],
                            'structural gain')
            for kind in ('history', 'movement'):
                n, both, better, worse = scope[pop][kind]
                require(both == post[pop][kind][1]+better-worse and both <= n, 'pairs')
        for mode in result['swaps'].values():
            require(mode['reversed'] == len(set(mode['reversed_rows'])) <= result['both_unlocked'],
                    'recipient branch constraint')
        for e in result['examples'].values():
            orig, only, removed = e['risk'][:3]
            require(e['double'] == (orig >= .5 and only >= .5 and removed < .5), 'example')
    print('M51 verified', len(p['attribution']), 'scoped comparisons')


if __name__ == '__main__':
    main()
