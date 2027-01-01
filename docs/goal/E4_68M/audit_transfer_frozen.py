"""Verify complete M80 transfers against archived arrays without refitting."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np


def read(folder, artifact, expected):
    raw=(folder/'done.json').read_bytes()
    assert sha256(raw).hexdigest()==expected
    assert sha256((folder/artifact).read_bytes()).hexdigest()==json.loads(raw)['files'][artifact]
    return np.load(folder/artifact,allow_pickle=False)


def main(job, parent, core):
    raw=(job/'done.json').read_bytes()
    manifest=json.loads(raw)
    result={'source':sha256(raw).hexdigest()}
    with read(job,'transfer.npz',result['source']) as z, read(core,'physical.npz',manifest['core']) as m:
        prev=(parent/'done.json').read_bytes()
        assert sha256(prev).hexdigest()==manifest['parent']
        p=json.loads(prev)
        old=np.array(p['roster']).reshape(39,34,-1)
        for name in ('fold','ids','linked','component','plain','baseline','reference','contact','active_block','fixed_block'):
            assert np.array_equal(z[name],m[name])
        keys=[k for k in p['columns'] if k in z and z[k].shape==(162,34)]
        assert len(keys)>=20
        for key in keys:
            a=z[key][:39]
            b=old[:,:,p['columns'].index(key)]
            assert abs(a-b).max()<1.e-9 and np.array_equal(a>=0.,b>=0.)
        for key,v in zip(manifest['columns'],np.array(manifest['roster']).transpose(2,0,1)):
            item=z[key][39:]
            assert np.array_equal(v,np.broadcast_to(item[:,None] if item.ndim==1 else item,v.shape))
        aux=~z['linked']
        assert not np.intersect1d(z['component'][aux],z['component'][:39]).size
        assert np.array_equal(aux[39:],manifest['outside'])
        assert np.array_equal(z['outside_quiet'],manifest['quiet'])
        assert np.array_equal(z['history_pairs'],manifest['history'])
        for group in ('extra','outside'):
            idx=np.flatnonzero(aux if group=='outside' else z['linked'] & (np.arange(162)>=39))
            result[group]={}
            for name in manifest['report'][group]:
                arm=z[name][idx]>=0.
                event=z['active_block'][idx]
                extra=arm&~z['baseline'][idx]
                uid,act=np.where(extra&event)
                result[group][name]=[[int(z['ids'][idx[j]]),int(a)] for j,a in zip(uid,act)]
                assert len(uid)==sum(manifest['report'][group][name]['extra'][:2])
        result['replay']=keys
        print(json.dumps(result,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
