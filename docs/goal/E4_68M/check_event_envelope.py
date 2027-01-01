"""Validate published M81 partitions, run identities and private replay receipt."""
import json
from hashlib import sha256
from pathlib import Path

from check_reference import data, receipt, lineage, require, RESULTS


def main():
    report = data('envproof1')
    lineage(report, owner='fullowner1', core='scaledcore1', inputs='expand1')
    job = receipt('envproof1')
    regression = receipt('test98')
    require(job['commit']==regression['commit'] and regression['exit']==0 and
            regression['tests']==[746,3156], 'regression')
    root = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations'
    for key, name in [('script','action_envelope'),('sectors','action_sectors')]:
        require(sha256((root/(name+'.py')).read_bytes()).hexdigest()==report[key], key)
    replay = json.loads((RESULTS/'M81_replay.json').read_text())
    require(replay['source']==job['hashes']['done.json'] and
            report['files']['envelope.npz']==job['hashes']['envelope.npz'], 'replay')
    for mode, expected in [('point',(107,5345,138)),('sector',(13,5163,240))]:
        table = report['report'][mode]
        for method in ('all','near'):
            rows = table['all'][method]
            require([v[0] for v in rows]==[253,5236,19,0], 'population')
            for parts in [('stop','request','extended'), ('f3','extra','outside'),
                          ('stop',*('sector'+str(k) for k in range(8)))]:
                for i in range(4):
                    for j in range(4):
                        require(sum(table[k][method][i][j] for k in parts)==rows[i][j],parts)
            for group in table.values():
                for i,(total,pos,neg,exact) in enumerate(group[method]):
                    require(0<=exact<=pos+neg<=total and (neg==0 if i==0 else pos==0),
                            'certification')
            require(table['missed'][method][0]==[9,0,0,0],'joint misses')
        rows = table['all']['all']
        private = replay[mode]
        require(private['rechecked']==5508 and private['both_missed']==9 and
                private['extra']==rows[0][1]-table['all']['near'][0][1], 'reconstruction')
        require((rows[0][1],sum(v[1]+v[2] for v in rows),private['both'])==expected,mode)
        print(mode,expected)


if __name__ == '__main__':
    main()
