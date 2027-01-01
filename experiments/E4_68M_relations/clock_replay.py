"""M83r. Recover auxiliary preprocessing and replay frozen logits. No training."""
import json
from pathlib import Path
import sys

import numpy as np
from . import sweep_clock as sc
from .sweep_clock import check, w, fw, digest, seal

PARENT = 'c5b493b06325a93be8a8adb706821a346056b7e5d4ba8cd830afd648a55454df'


def insert(mapping,key,value):
    check(key not in mapping,'preprocessing key collision '+key)
    mapping[key] = value


def main(out,data,core,cache,taps,original,cap,*batches):
    sc.torch.set_num_threads(3)
    z,bank,pins = sc.capture(out,data,core,cache,taps,cap,batches)
    parent = json.loads((original/'done.json').read_bytes())
    check(parent['script']==digest(Path(sc.__file__)) and
          parent['formula']==digest(Path(fw.__file__)) and parent['pins']==pins,'version')
    new = {}
    records = []
    with w.ig.pp.artifact(out,original,PARENT,'window.npz') as raw:
        check(all(np.array_equal(value,raw[k]) for k,value in z.items()) and
              np.array_equal(raw['pixel'],bank['pixel']),'selection')
        for f in range(4):
            val = z['fold']==f
            tr = z['use'] & ~val[:,None]
            loc = bank['loc']
            time,g,geo = sc.design(z,bank,tr)
            native,stats = sc.standard(bank['hidden'],loc,tr)
            check(np.array_equal(geo,raw[f'geo_{f}']) and
                  np.array_equal(stats,raw[f'native_{f}']),'retained stats')
            basis = np.column_stack([np.ones(fw.BINS),2.*fw.TIME-1.])
            for key in (*sc.ARMS,'roll','global','reverse'):
                feature = time if key=='time' else g
                b = basis[:,:1] if key=='constant' else basis
                address = loc[val]
                if key in ('time','geometry'):
                    x = native[:,:0]
                elif key in ('rgbd','broadcast'):
                    query = loc if key=='rgbd' else bank['hist'][loc]
                    address = query[val]
                    u = bank['rgbd'] if key=='rgbd' else bank['mean']
                    _,scale = sc.standard(u,query,tr)
                    tag = f'normalization_{key}_{f}'
                    check(tag not in raw,'unexpected existing parameter')
                    insert(new,tag,scale)
                    x = (u-new[tag][:-1])/new[tag][-1]
                elif key in ('roll','global'):
                    u = bank['shifted'] if key=='roll' else bank['mean'][bank['hist']]
                    x = (u-stats[:-1])/stats[-1]
                else:
                    x = native
                    if key=='reverse':
                        address = address[:,:,::-1]
                name = key if key in sc.ARMS else 'timed'
                pred = fw.body(raw[f'{name}_{f}'],feature[val],x,address,b)
                ref = raw['logits_'+key][val]
                err = float(abs(pred-ref).max())
                check(err<1.e-10 and np.array_equal(fw.distribution(pred)[1]>=np.log(2.),
                      fw.distribution(ref)[1]>=np.log(2.)),'replay '+key)
                records.append([int(f),key,int(pred.size),err])
            print('verified',f,flush=True)
    check(len(new)==8 and len(records)==48,'complete')
    sha = w.save(out,'preprocessing.npz',**new)
    with np.load(out/'preprocessing.npz',allow_pickle=False) as archive:
        check(set(archive.files)==set(new) and all(np.array_equal(archive[k],v)
              for k,v in new.items()),'supplement')
    seal(out,files={'preprocessing.npz':sha},parent=PARENT,script=digest(Path(__file__)),
         shapes={k:list(v.shape) for k,v in new.items()},records=records,
         scope='M83 reconstruction only. Use with the original window.npz. No new fit.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
