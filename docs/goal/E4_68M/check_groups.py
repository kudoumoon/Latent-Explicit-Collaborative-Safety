"""Reconcile M50 version chains, training roster checks and paired contrasts."""
from check_reference import data, lineage, reconcile, require


def main():
    bank, fit, score = (data(k+'1') for k in ['bundleread', 'bundlefit', 'bundlescore'])
    lineage(bank, fit='alignedfit1', reference='transfer1', identity='trans1')
    require(bank['rows'] == 279 and max(bank['drift'].values()) == 0, 'fold bank')
    lineage(fit, bank='bundleread1', oldfit='alignedfit1', oldscore='alignedscore1',
            transfer='transfer1', density='density1', site='site1')
    lineage(score, training='bundlefit1', owner='fullowner1', model='pipeline1',
            swaps='conswap1', site='site1')
    reconcile(score['panels'])
    counts = 0
    for arm, panel in fit['summary'].items():
        require(panel['multiple'] >= panel['order_changed'] and
                panel['groups'] >= 5508-panel['empty'] and panel['empty'] == score['empty'][arm]['n'],
                'support counts')
        for mode, folds in panel['fits'].items():
            counts += len(folds)
            require(len(folds) == 4 and all(0 < f['positive'] < f['known'] and f['grad'] < 1e-5
                                            and len(f['hist']) == len(set(f['hist'])) for f in folds),
                    'fold checks')
            require(not set.intersection(*(set(f['hist']) for f in folds)), 'training overlap')
            name = arm+'_'+mode
            row = score['groups'][name]
            require(row['active_double'] <= row['active_alarm'] <= 54 and
                    row['all_double'] <= row['cert_winner'] <= 90, 'group deletion')
            require(sum(score['locations'][name]['top']) == 90, 'location counts')
    require(counts == 72, 'model count')
    for names, entry in score['changes'].items():
        a, b = names.split('__')
        delta = entry['remote']
        population = delta['by_component']
        total = sum(population.values())
        pairs = entry['result']['remote_all']
        require(len(population) == 21 and total == delta['net'] ==
                pairs['fixed_pairs']-pairs['broken_pairs'], 'pair diff')
        require(total-max(population.values()) == delta['worst_delete'] and
                delta['stable'] == (delta['worst_delete'] > 0 and total > 0), 'drop-one')
        for part in ['original', 'all']:
            for scope in ['all', 'remote']:
                row = entry['result'][scope+'_'+part]
                m = score['panels'][scope][part]['methods']
                for label, key in [('danger', 'hit'), ('free', 'false_free'), ('contact', 'false_contact')]:
                    require(m[a][key]-m[b][key] == row['gained'][label]-row['lost'][label], names)
    c = score['changes']
    require(score['primary'] == all(c['hy_full__hy_'+k]['remote']['stable'] for k in ('peak','count')),
            'primary')
    r = c['hy_full__hy_native']['result']['all_all']
    require(score['no_new_miss_or_contact'] == (r['lost']['danger'] == r['gained']['contact'] == 0),
            'safety gate')
    print('M50 fits, stable pair advantage, no new misses/contact',
          counts, score['primary'], score['no_new_miss_or_contact'])


if __name__ == '__main__':
    main()
