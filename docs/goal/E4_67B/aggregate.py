"""Recompute pair-level summaries. A missing contrast never counts as zero."""
import json
import statistics
import sys
from pathlib import Path


def stats(v):
    if not v:
        return {'n':0, 'median':None}
    return dict(n=len(v),median=statistics.median(v),mean=statistics.mean(v),
                positive=sum(x>0 for x in v),zero=v.count(0),low=min(v),high=max(v))


def analyze(pairs):
    report = dict(pairs=len(pairs),native=stats([p['native_gap'][0] for p in pairs]),
                  stable_bank=[p['bank_free'] for p in pairs])
    for kind in ('target','off','transport','background'):
        v = [p['observations'][kind] for p in pairs if kind in p['observations']]
        matched = [r for r in v if r['matched']]
        report[kind] = dict(
            all_contrasts=stats([r['equal'] for r in v]),
            relative_B15=stats([r['relative']['15'] for r in v]),
            relative_B33=stats([r['relative']['33'] for r in v]),
            requested=stats([r['gain'][0] for r in v]),
            plus=stats([r['gain'][4] for r in v]),minus=stats([r['gain'][5] for r in v]),
            stop=stats([r['gain'][1] for r in v]),
            target_minus_control_all=stats([r['did'] for r in v]),
            target_minus_control_matched=stats([r['did'] for r in matched]),
            bank_matched=stats([r['did_bank'] for r in matched if r['did_bank'] is not None]),
            bank_contrast=stats([r['free_bank'] for r in v if r['free_bank'] is not None]))
    return report


if __name__ == '__main__':
    pairs = json.loads(Path(sys.argv[1]).read_bytes())['pairs']
    if [r['split'] for r in pairs] != ['train']*4 + ['dev']*4:
        raise ValueError('panel changed')
    print(json.dumps({name:analyze(selected) for name,selected in
                      [('all',pairs),('train',pairs[:4]),('dev',pairs[4:])]},
                     sort_keys=True,allow_nan=False,indent=2))
