"""M78b. Compare before/after losses and the fixed threshold at identical coverage."""
import json
from hashlib import sha256
from pathlib import Path
from check_reference import RESULTS,data,receipt,lineage,require
from check_event_field import close


def main():
    p=data('triadlaw1')
    prev=data('fixlaw1')
    lineage(p,parent='fixlaw1')
    require(receipt('triadlaw1')['hashes']['triples.npz']==p['files']['triples.npz'],'artifact')
    require(receipt('test94')['exit']==0 and
            receipt('triadlaw1')['commit']==receipt('test94')['commit'],'tests')
    code=Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/triad_law.py'
    require(sha256(code.read_bytes()).hexdigest()==p['script'],'source')
    require(p['report'].keys()==prev['report'].keys(),'coverage')
    audit=json.loads((RESULTS/'M78b_parity.json').read_text())
    require(audit.keys()==p['report'].keys(),'audit coverage')
    for name,r in p['report'].items():
        prior=prev['report'][name]
        a,b,o,x=(r[k] for k in ['complete','partial','original','all'])
        require([v[0] for v in (a,b,o,x)]==[137097,371,4005,137468],'sizes')
        require(a[1]==prior['triangles'][1] and r['minimum']>=-1.e-12,'count')
        close([u+v for u,v in zip(a,b)],x)
        close([prior['all'][2]],[x[2]])
        require(a[2]-a[3]>=r['bound']-1.e-10 and r['bound']>=0.,'guarantee')
        v=audit[name]
        close([v[4],sum(v[5:8]),v[8]],[a[2]-a[3],x[2]-x[3],0.])
        require(v[2]==0 and v[1]<=v[0] and v[3]<=v[1],'parity')
        require(v[6]<0 if x[1] else v[6]==0,'change stratum')
        print(name,'before/after',*[round(v/x[0],9) for v in x[2:4]],
              'complete gain and bound',round(a[2]-a[3],8),round(r['bound'],8),
              'flips',a[4:],'partial',b[1],round(b[2]-b[3],8),b[4:],
              'original',o[1],o[4:])
    print('M78b public checks passed')


if __name__=='__main__':
    main()
