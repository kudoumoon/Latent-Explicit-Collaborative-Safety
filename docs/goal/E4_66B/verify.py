"""Recompute decisions and separate within-length scheduling from length choice."""
import gzip
import json
from collections import Counter
from pathlib import Path

from experiments.E4_66B_correction.evaluate import score
from experiments.E4_64_joint.panel import groups, sha, require

DATA = Path(__file__).parent / 'data'


def main():
    records = DATA/'events.jsonl.gz'
    for file, digest in json.loads((DATA/'done.json').read_text()).items():
        require(sha(DATA/file) == digest, file)
    require(json.dumps(score(records),sort_keys=True,allow_nan=False) ==
            (DATA/'results.json').read_text(), 'score mismatch')
    env, _, _, observed, _ = groups()
    result = {k: Counter() for k in ('original','reverse')}
    with gzip.open(records,'rt') as f:
        for line in f:
            r = json.loads(line)
            h = r['h']
            if r['removal'] or not observed[h]:
                continue
            c = result[('original','reverse')[r['flip']]]
            a, b = (r['selected'][k] for k in ('feedback','length'))
            if b >= 0:
                c['queries'] += 1
                opp = (b+3)%6
                tied = r['v3'][opp]=='PASS'
                c['longest_ties'] += int(tied)
                if tied:
                    c['first_hit_tie'] += int(r['hit'][b]>=0)
                    c['other_hit_tie'] += int(r['hit'][opp]>=0)
                    c['risk_hit_tie'] += int(r['hit'][a]>=0)
                if r['hit'][a]>=0:
                    c['risk_hit_low'] += int(r['scores']['feedback'][a] < 0)
                    c['risk_hit_high'] += int(r['scores']['feedback'][a] >= 0)
            if a != b:
                same = 'same_length' if a%3==b%3 else 'different_length'
                c[same] += 1
                for j,tag in [(a,'win'),(b,'loss')]:
                    if r['hit'][j] >= 0:
                        require(env[6*h+j]['truth']=='PENETRATION', 'direction')
                        c[same+'_'+tag] += 1
            for j in range(6):
                v = env[6*h+j]
                if v['truth']!='PENETRATION' or float(v['radius'])!=.008 or abs(
                        float(v['length'])-float(v['first'])-.08)>1.e-8:
                    continue
                opp = (j+3)%6
                if env[6*h+opp]['truth']!='CONTACT':
                    continue
                c['hard'] += 1
                require(r['v3'][opp]=='PASS','contact')
                c['measured_contact'] += int(r['physical'][opp]=='CONTACT')
                if r['scores']['av'][j] <= r['scores']['av'][opp]:
                    c['wrong'] += 1
                    for role in ('feedback','swap_feedback','length'):
                        c['wrong_recovered_'+role] += int(r['v3'][j]=='REJECT' or
                            (r['selected'][role]==j and r['hit'][j]>=0))
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
