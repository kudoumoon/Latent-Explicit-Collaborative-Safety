"""Separate archived policy inputs from offline assessment of matched choices."""
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

from experiments.E4_02_history.analyze import check, records

SOURCE = Path('outputs/E4_17_trajectory/run_20261217_121556_882776/records.jsonl')
DETAIL = Path('outputs/E4_24_body/run_20261217_140339_214628/requests.jsonl')
ANGLES = (45, 90, 135)
GAPS = ('dense', 'current', 'index')
POLICIES = ('dense', 'tie_negative', 'current', 'index', 'missing', 'positive', 'negative')
LABEL = {'FREE': 'F', 'PENETRATION': 'P', 'CONTACT': 'C', 'UNKNOWN': 'U'}


def candidates(angle, length_id):
    check(angle in ANGLES and length_id in (0, 1), 'request')
    offset = 2*(angle//45)
    return offset+length_id, 16-offset+length_id


def observe_only(r, x, i):
    check((x['key'], x['candidate'], x['base']) == (r['key'], i, r['v1']['decisions'][i]),
          'identity')
    return dict(candidate=i, decision=x['base'], missing=None if x['v1'] is None else x['v1']['count'],
                required=x['required'], dense=r['dense'][i], index=r['index']['gaps'][i])


def select(items):
    check(len(items) == 2, 'pair')
    a, b = sorted(items, key=lambda z: z['candidate'])
    check(a['candidate'] != b['candidate'], 'same action')
    for source in ('dense', 'index'):
        check(len(a[source]) == len(b[source]) == 13, 'measurement count')
        for left, right in zip(a[source], b[source], strict=True):
            check((left is None) == (right is None), 'shared observation set')
            check(left is None or (math.isfinite(left) and math.isfinite(right)), 'non-finite gap')
    for item in (a, b):
        check((item['required'] is None) == (item['missing'] is None), 'missing count')
        if item['required'] is not None:
            check(item['required'] > 0 and 0 <= item['missing'] <= item['required'], 'coverage')
    check((a['required'] is None) == (b['required'] is None), 'single reset')
    if a['required'] is None:
        coverage = [None, None]
    else:
        coverage = [Fraction(i['missing'], i['required']) for i in (a, b)]
    preferred = None if coverage[0] == coverage[1] else int(coverage[1] < coverage[0])
    default = preferred if preferred is not None else 0
    choices = dict(positive=0, negative=1, missing=default)
    gaps, by_gap = {}, {}
    for g in GAPS:
        if g == 'current':
            z = [x['dense'][-1] for x in (a, b)]
        else:
            z = [min((v for v in x[g] if v is not None), default=None) for x in (a, b)]
        gaps[g] = z
        by_gap[g] = None if z[0] == z[1] else int(z[1] > z[0])
        choices[g] = default if by_gap[g] is None else by_gap[g]
    tied = preferred is None and by_gap['dense'] is None
    choices['tie_negative'] = 1 if tied else choices['dense']
    return dict(choices=choices, gaps=gaps, gap_only=by_gap, tie=tied,
                v1=[x['decision'] for x in (a, b)],
                coverage=[None if x is None else str(x) for x in coverage],
                point_veto=[x is not None and x < -.001 for x in gaps['dense']])


def blind(observations):
    for key, info in observations:
        for angle in ANGLES:
            for j in (0, 1):
                ids = candidates(angle, j)
                pair = [info[i] for i in ids]
                result = select(pair)
                check(result == select(pair[::-1]), 'query order changed')
                yield dict(key=key, angle=angle, distance=(.45, .9)[j], ids=ids, **result)


def reason(r, truth):
    if r['past'] == 'UNKNOWN':
        return 'outside_prefix'
    if r['past'] == 'PENETRATION':
        return 'penetrated_prefix'
    check(r['past'] in ('FREE', 'CONTACT'), 'past')
    return 'outside_action' if 'U' in truth else 'valid'


def assess(rows, source):
    for row in rows:
        r = source[row['key']]
        truth = ''.join(LABEL[r['labels'][i]] for i in row['ids'])
        grid = [r['grid_gaps'][i] for i in row['ids']]
        yield dict(row, truth=truth, reason=reason(r, truth),
                   box_veto=[v is not None and v < -.001 for v in grid])


def mistakes(row, method):
    y = row['truth']
    return y[row['choices'][method]] == 'P' and 'PP' != y


def group(rows):
    def loss(x, method):
        return int(mistakes(x, method))

    per_scene = {}
    for x in rows:
        scene = x['key'][:3]
        info = per_scene.setdefault(scene, [0, 0])
        info[0] += 1
        info[1] += loss(x, 'dense')
    k = sum(b > 0 for _, b in per_scene.values())
    tags = Counter(x['truth'] for x in rows)
    scores = {}
    for method in POLICIES:
        chosen = Counter(x['truth'][x['choices'][method]] for x in rows)
        scores[method] = dict(picks=chosen, avoidable=sum(loss(x, method) for x in rows))
    return dict(n=len(rows), scenes=len(per_scene), truth=tags, methods=scores,
                k=k, best_possible_sign_p=min(1., 2.**(1-k)), scene_counts=per_scene,
                ties=sum(r['tie'] for r in rows),
                tied_expected_errors=sum((loss(r, 'dense')+loss(r, 'tie_negative'))/2 for r in rows),
                random_expected_errors=sum(t.count('P') == 1 for t in (r['truth'] for r in rows))/2,
                gap_only_different={name: sum(r['gap_only'][name] is not None for r in rows)
                                    for name in GAPS})


def summarize(rows):
    check(len(rows) == len({(x['key'], x['angle'], x['distance']) for x in rows}) == 1056, 'panel')
    summary = {}
    for angle in ANGLES:
        initial = [x for x in rows if x['angle'] == angle]
        check(len(initial) == 352, 'angle')
        valid = [x for x in initial if x['reason'] == 'valid']
        both = [x for x in valid if x['v1'] == ['UNKNOWN', 'UNKNOWN']]
        primary = [x for x in both if not any(x['point_veto'])]
        diagnostic = [x for x in primary if not any(x['box_veto'])]
        summary[str(angle)] = dict(screening=Counter(x['reason'] for x in initial),
                                   valid=group(valid), unknown=group(both),
                                   residual=group(primary), known_grid=group(diagnostic))
    return dict(angles=summary, unpaired=176*4, necessary_condition=summary['45']['residual']['k'] >= 6)


def run(out):
    out.mkdir()
    source, detail = records(SOURCE), records(DETAIL)
    check([r['key'] for r in source] == [f's{i:02d}_w{j}' for i in range(44) for j in range(4)],
          'windows')
    check(len(detail) == 2816, 'requests')
    observations = [(r['key'], [observe_only(r, detail[16*j+i], i) for i in range(16)])
                    for j, r in enumerate(source)]
    sealed = out/'blind.jsonl'
    with sealed.open('x') as handle:
        for x in blind(observations):
            print(json.dumps(x, allow_nan=False, separators=(',', ':')), file=handle)
    for j, r in enumerate(source):
        for i, label in enumerate(r['labels']):
            old = detail[16*j+i]
            check((old['truth'], old['past']) == (label, r['past']), 'truth identity')
    check(Counter(x['truth']+'_'+x['base'] for x in detail if x['eligibility'] == 'valid') ==
          {'FREE_PASS': 7, 'FREE_UNKNOWN': 2616, 'PENETRATION_UNKNOWN': 29,
           'PENETRATION_REJECT': 82}, 'denominators')
    rows = list(assess(records(sealed), {x['key']: x for x in source}))
    with (out/'pairs.jsonl').open('x') as handle:
        for x in rows:
            print(json.dumps(x, allow_nan=False, separators=(',', ':')), file=handle)
    with (out/'summary.json').open('x') as handle:
        print(json.dumps(summarize(rows), indent=2, allow_nan=False), file=handle)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    if sys.argv[2:] == ['check']:
        check(summarize(records(dest/'pairs.jsonl')) == json.loads((dest/'summary.json').read_text()),
              'summary')
        print('recount OK')
    else:
        check(len(sys.argv) == 2, 'mode')
        run(dest)
