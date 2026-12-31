"""Reconcile the public M23 and M33-M36 summaries. No sensor files required."""
from hashlib import sha256
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parent/'results'


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def receipt(job):
    return json.loads((RESULTS/f'm68{job}.run.json').read_bytes())


def data(job):
    proof = receipt(job)
    blob = (RESULTS/f'm68{job}.json').read_bytes()
    require(proof['exit'] == 0 and sha256(blob).hexdigest() == proof['hashes']['done.json'],
            f'invalid release {job}')
    return json.loads(blob)


def lineage(info, **items):
    for name, job in items.items():
        require(info[name] == receipt(job)['hashes']['done.json'], f'{name} version')


def reconcile(panels):
    for panel, splits in panels.items():
        whole, user, extra = (splits[k] for k in ('all', 'original', 'extended'))
        pop = whole['population']
        for item in ('danger', 'free', 'contact'):
            require(pop[item] == user['population'][item]+extra['population'][item], panel)
        for mode, method in whole['methods'].items():
            for metric in ('hit', 'miss', 'false_free', 'false_contact'):
                require(method[metric] == user['methods'][mode][metric]
                        + extra['methods'][mode][metric], f'partition {panel} {mode}')
            for split in splits.values():
                base = split['methods']['m23_hy']
                row = split['methods'][mode]
                require(row['hit']+row['miss'] == split['population']['danger'], 'hazard count')
                for key, cat in [('hit', 'danger'), ('false_free', 'free'),
                                 ('false_contact', 'contact')]:
                    require(row[key]-base[key] == row['added'][cat]-row['removed'][cat],
                            f'paired change {mode} {cat}')


def timing():
    from collections import Counter

    initial, extra = data('scoped1'), data('cadence1')
    lineage(initial, plan='askplan1', update='askupdate1', read='askread1',
            owner='fullowner1', model='pipeline1', fit='transfer1', density='density1',
            frozen='leverage1')
    lineage(extra, prior='scoped1', plan='askplan1', owner='fullowner1')
    rows = extra['original_rows']
    require(len(rows) == len({tuple(r['key']) for r in rows}), 'duplicate records')
    histories = {r['key'][1] for r in rows}
    counts = Counter()
    total, covered, swept = 0, 0, 0
    for index, arm in enumerate(data('askupdate1')['arms']):
        records = [r for r in rows if r['key'][0] == index]
        for r in records:
            frame = [t for t, gap in zip(extra['frames'], r['gap_mm'], strict=True) if gap < -1.]
            require(frame == r['frames'] and r['key'][2] == 0, 'time grid')
            counts.update(r['response'][36-t] for t in frame)
        primary = initial['summary'][arm]
        cohort = extra['summary'][arm]
        hits = primary['hits']
        total += sum(hits)
        covered += sum(hits[1:])
        swept += cohort['all']['all'][0]
        require(cohort['all']['three'][:2] == [sum(hits[1:]), sum(i*n for i, n in enumerate(hits))],
                'overlap replay')
        require(cohort['original']['all'][:2] == [sum(bool(r['frames']) for r in records),
                                                 sum(len(r['frames']) for r in records)],
                'user time count')
        for part in ('original', 'extended'):
            ref = initial['results'][arm][part]['methods']
            new = extra['results'][arm][part]['methods']
            require(ref['coarse'] == new['three'], 'three-frame coarse replay')
            require(new['deepest'] == new['fixed25'], 'change lists for single-stamp controls')
    print('Motion supports reviewed', total, 'three-stamp overlap', covered,
          'full-clock overlap', swept)
    print('Original request records', len(rows), 'unique requests', len(histories),
          'record-stamp reply counts', dict(counts))


def summary():
    prior = data('pipescore1')
    fitted, score = data('alignedfit1'), data('alignedscore1')
    extra, numerical = data('matcheck2'), data('poolcheck2')
    before, swap = data('conseqscore1'), data('conswap1')
    lineage(prior, model='pipeline1')
    lineage(numerical, fit='conseqfit1', scoring='conseqscore1', site='site1', cache='taps1')
    lineage(score, training='alignedfit1', baseline='conseqscore1', model='pipeline1',
            panel='relfit2', density='density1', swaps='conswap1', owner='fullowner1',
            site='site1', transfer='transfer1')
    lineage(fitted, prior='density1', clock='clock2', site='site1', fit='transfer1')
    lineage(extra, fit='alignedfit1', score='alignedscore1', owner='fullowner1',
            clock='clock2', site='site1', swaps='conswap1')
    lineage(swap, score='conseqscore1', train='conseqfit1')
    require(max(fitted['replay'].values()) <= 1.e-6, 'displacement replay')
    require(receipt('matcheck1')['exit'] == 143 and receipt('binding1')['exit'] != 0
            and receipt('poolcheck1')['exit'] == 1,
            'retain failed jobs')
    for record in (before, score):
        reconcile(record['panels'])
    method = score['panels']['all']
    print('Development alarms. Counts are not executed actions.')
    print('model                 all miss/free/contact     original miss/free/contact    both/349')
    keys = ['miss', 'false_free', 'false_contact']

    def display(name, both):
        fields = ['/'.join(str(method[s]['methods'][name][m]) for m in keys)
                  for s in ('all', 'original')]
        print(f'{name:24s} {fields[0]:24s} {fields[1]:25s} {both}')

    for arm in ('geometry', 'hy'):
        base = prior['results']['all']['methods'][arm]['values']
        for part, prefix in [('all', ''), ('original', 'original_')]:
            for key in keys:
                require(base[prefix+key] == method[part]['methods']['m23_'+arm][key],
                        'M23 replay')
        display('m23_'+arm, base['swap_both'])
    for name, row in extra['results'].items():
        arm = name.split('_')[0]
        ref = extra['results'][arm+'_correspond']
        fields = row['alarms']['result']
        require(abs(row['interval_mm']-score['locations'][name]['error_mm']) < 1.e-7,
                'interval metric')
        require(sum(sum(x) for x in row['delta']) == 4065, 'site count')
        require(sum(score['locations'][name]['top']) == 90, 'position coverage')
        for split, values in fields.items():
            old = ref['alarms']['result'][split]
            require(values['both']-old['both'] == values['fixed_pairs']-values['broken_pairs'],
                    'paired alarm count')
            cohort, part = split.split('_')
            group = score['panels'][cohort][part]['methods']
            for key, cat in [('hit', 'danger'), ('false_free', 'free'), ('false_contact', 'contact')]:
                diff = group['own_'+name][key]-group['own_'+arm+'_correspond'][key]
                require(diff == values['gained'][cat]-values['lost'][cat], 'same-arm changes')
        display('own_'+name, fields['all_all']['both'])
    print('M34 paired HY swaps', swap['groups']['all']['hidden']['originally_both'],
          '->', swap['groups']['all']['hidden']['after_both'])
    print('M33 normalization replay support flips',
          {k: v['oof_support_flips'] for k, v in numerical['results'].items()})
    timing()
    print('Release counts and cited digests are consistent.')


if __name__ == '__main__':
    summary()
