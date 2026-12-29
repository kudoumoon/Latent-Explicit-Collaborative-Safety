"""Compare sealed F/G F3-train score summaries without opening any private CSV.

python -B -m experiments.E4_68G_relations.compare OUT F68MIN1/done.json SCORE_DIR ...
Input directories contain F.score summary.json. Exported JSON summaries also work.
The 13 parent scenes are the units for deletion sensitivity. Seeds are repeated fits.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


PUBLIC = '4c92345ce3c101508e6085e6be28bfb63a9804305a0b9b7d8713101de2fe02bb'
TARGET = '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333'
SCOPE = 'F3_13_joint_v2 train only'
SUFFIXES = ('', '_6801', '_6802', '_6803')
PARENTS = tuple(f'{n:02d}' for n in range(1, 14))
# The F export reformats summary.json but retains the corresponding CSV digest.
# These identifiers distinguish F.depth from G.depth and F.absolute from G.absolute.
HISTORY = {
    '79c1aa95ccbf37462e9c5effbb24a5961ceabdff99a4e1214848cf2d94499714': 'f68score0',
    'c6d7bd9145f0cf78e3ddad019cc6077ae4286b39078a485e9508f6cbeec1e26e': 'f68score1',
    'de13fd7b0b0f2165bae9d3f6e7cab6dfde010b51edd823719f766f7a6c02c791': 'f68score2',
    'b61e70540e51f028171bbc8d205b21aafb60530938ee705b47f01e6749f75acd': 'f68score3',
}
ROSTER = dict(n=1326, block=345, free=977, contact=4)


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def family(name):
    for suffix in SUFFIXES[1:]:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def complete(names):
    bases = sorted({family(name) for name in names})
    require(bases and set(names) == {k+s for k in bases for s in SUFFIXES},
            'each score arm requires ensemble and all three seeds')
    return bases


def metrics(row, geometry=False):
    """Keep the denominator, ties and saturated logit contrasts explicit."""
    risk = dict(ROSTER, **{k: row[k] for k in ('brier', 'missed', 'false_free', 'false_contact')}) \
        if geometry else row['risk']
    require(all(risk[k] == v for k, v in ROSTER.items()), 'risk roster')
    for key, n in [('alt', 208), ('swap', 90), ('did', 62)]:
        pair = row['logit']['did'] if key == 'did' else row[key]
        require(pair['n'] == sum(pair[m] for m in ('win', 'tie', 'loss')) and
                pair['n'] + pair.get('saturated', 0) == n and pair.get('total', n) == n,
                'comparison count '+key)
    result = dict(risk=risk, alt=row['alt'], swap=row['swap'], did_logit=row['logit']['did'])
    if not geometry:
        full, old = row['local']['full'], row['local']['pre48']
        future = row['future']
        require((full['active']['n'], full['static']['n'], old['active']['n'], old['static']['n'],
                 future['positive_actions']) == (78, 20, 77, 20, 95), 'retrieval roster')
        result.update(active=full['active'], static=full['static'], sync=future,
                      pre48={k: old[k] for k in ('active', 'static')})
    return result


def summarize(entry, geometry=False):
    result = metrics(entry['all'], geometry)
    if geometry:
        parents = entry['parents']
    else:
        require(set(entry['parents']) == set(PARENTS), 'parent roster')
        parents = [entry['parents'][p] for p in PARENTS]
        require(all(p['risk']['n'] == 102 for p in parents), 'unequal parent size')
        for key in ('active', 'static', 'sync'):
            matches = [p['future'] if key == 'sync' else p['local']['full'][key] for p in parents]
            denominator = 'positive_actions' if key == 'sync' else 'n'
            for field in (denominator, 'hit1', 'hit4', 'joint1', 'joint4'):
                require(sum(r[field] for r in matches) == result[key][field],
                        'parent retrieval mismatch')
        result.update(prediction=entry['prediction'])
    risk = [p if geometry else p['risk'] for p in parents]
    brier = [p['brier'] for p in risk]
    require(len(brier) == 13 and all(0 <= b <= 1 for b in brier) and
            math.isclose(math.fsum(brier)/13, result['risk']['brier'], rel_tol=0., abs_tol=1e-12),
            'parent Brier mismatch')
    for k in ('missed', 'false_free', 'false_contact'):
        require(sum(p[k] for p in risk) == result['risk'][k], 'parent alerts mismatch')
    for k in ('alt', 'swap', 'did_logit'):
        pairs = [p['logit']['did'] if k == 'did_logit' else p[k] for p in parents]
        for field in ('n', 'win', 'tie', 'loss'):
            require(sum(p[field] for p in pairs) == result[k][field], 'parent pair mismatch')
    result['parent_brier'] = brier
    if 'attribution' in entry:
        result['attribution'] = {}
        for name, row in entry['attribution'].items():
            alt = metrics(row)
            alt['brier_change'] = alt['risk']['brier'] - result['risk']['brier']
            result['attribution'][name] = alt
    return result


def sensitivity(primary, other):
    """Paired difference is primary minus reference. No refits, no p-values."""
    require(len(primary) == len(other) == 13, 'thirteen matched parents required')
    delta = [a-b for a, b in zip(primary, other)]
    mean = math.fsum(delta)/13
    leave = [math.fsum(delta[:i] + delta[i+1:])/12 for i in range(13)]
    reverse = [i+1 for i, value in enumerate(leave) if mean*value < 0]
    return dict(delta=mean, parent_delta=delta, lower=sum(v < 0 for v in delta),
                tied=sum(v == 0 for v in delta), higher=sum(v > 0 for v in delta),
                leave_one_out=leave, minimum=min(leave), maximum=max(leave),
                reversals=len(reverse), reversed_omissions=reverse,
                tied_omissions=[i+1 for i, v in enumerate(leave) if v == 0])


def compare(geometry, *scores):
    inputs = []

    def read(path, file):
        body = (path/file if path.is_dir() else path).read_bytes()
        doc = json.loads(body)
        inputs.append(dict(sha256=sha256(body).hexdigest()))
        return doc

    geo = read(geometry, 'done.json')
    require(geo['files']['public'] == PUBLIC and geo['files']['target'] == TARGET, 'geometry join')
    inputs[-1]['source'] = 'f68min1'
    methods = {'raw': summarize(geo['methods']['raw'], True)}
    arms = []
    for path in scores:
        doc = read(path, 'summary.json')
        require(doc['scope'] == SCOPE and doc['public'] == PUBLIC and doc['targets'] == TARGET
                and doc['threshold'] == .5 and doc['taps'] == [0, 24, 36, 44, 48], 'score join')
        history = HISTORY.get(doc['private_sha256'])
        prefix = 'F.' if history else 'G.'
        names = complete(doc['methods'])
        inputs[-1].update(source=history or 'G', script=doc['script'], arms=names)
        for name in names:
            base = prefix+name
            require(base not in arms, 'duplicate arm '+base)
            arms.append(base)
            for suffix in SUFFIXES:
                entry = doc['methods'][name+suffix]
                methods[base+suffix] = summarize(entry)
    require('G.early' in arms, 'missing G.early')
    paired = {}
    for suffix in SUFFIXES:
        key = 'G.early'+suffix
        primary = methods[key]['parent_brier']
        controls = ['raw'] + [a+suffix for a in arms if a != 'G.early']
        paired[key] = {k: sensitivity(primary, methods[k]['parent_brier']) for k in controls}
    return dict(scope=SCOPE, inputs=inputs, public=PUBLIC, targets=TARGET, threshold=.5,
                primary='G.early', methods=methods, vs_early=paired,
                notes=dict(
                    parents='Arrays follow parents 1 to 13. All omissions use the same OOF fits.',
                    delta='Brier early minus control. Reversal means a strict change in sign.',
                    seeds='No suffix means ensemble. Match equal seed suffixes. Raw is deterministic.',
                    units='13 parents. Repeated fits, paired histories and actions are dependent.',
                    retrieval='Top one and four. Raw has no local nominations.',
                    attribution='Aggregate only. Positive brier_change means removal worsens Brier.',
                    without='G removes event. F anchor/sensor remove the correction.',
                    mean_action='Replace that term by its mean across 34 proposals in one history.',
                    mean_history='Mean across three histories per action. Offline diagnostic only.',
                    interaction='Two separate means do not identify the joint additive intervention.'))


def main(out, geometry, *scores):
    result = compare(geometry, *scores)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, allow_nan=False, indent=2, sort_keys=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
