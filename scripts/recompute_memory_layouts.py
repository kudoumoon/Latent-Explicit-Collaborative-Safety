"""Rebuild a published simulation from its precise archived source tree.

Use a fresh git archive of the reported commit and run this script from that
root. Does not create a formal test, change config, or bypass an admission gate.
"""
from pathlib import Path
import argparse
import json
import runpy
import sys
import csv

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['E2_09_verify','E2_10_action'])
    parser.add_argument('published',type=Path,help='Published directory with execution.csv and checks.json')
    parser.add_argument('destination',type=Path,help='New output directory for this independent reconstruction')
    args=parser.parse_args()
    if not __debug__:
        raise ValueError('assertions required')
    stage=Path('experiments')/args.stage
    src=stage/'run.py'
    manifest=json.loads((args.published/'snapshot_manifest.json').read_bytes())
    sys.path[:0]=[str(stage.resolve()),str(Path('src').resolve())]
    runner=runpy.run_path(str(src))
    for name,h in manifest['files'].items():
        if name.startswith('code/'):
            assert runner['sha'](Path(name[5:]))==h,name
    cfg=json.loads((stage/'config.json').read_bytes())
    runner['approval'](cfg)
    assert manifest['experiment_id']==cfg['id']
    assert runner['sha'](args.published/'execution.csv')==manifest['files']['execution.csv']
    with (args.published/'execution.csv').open() as f:
        expected=list(csv.DictReader(f))
    args.destination.mkdir(parents=True,exist_ok=False)
    for seed in cfg['seeds']:
        data=runner['layout']((seed,cfg,args.destination/str(seed)),runner['fingerprint'])
        for name,tab in zip(['results','events','visits','execution'],data):
            runner['csvfile'](args.destination/str(seed)/(name+'.csv'),tab)
        assert [{k:str(v) for k,v in row.items()} for row in data[-1]]==[
            r for r in expected if r['seed']==str(seed)]
        print('input and prefix match',seed,flush=True)
    ignore={'temp_bytes','query_ns','prune_ns','update_ns'}
    for name in ['results','events','visits']:
        path=args.published/(name+'.csv')
        assert runner['sha'](path)==manifest['files'][path.name]
        with path.open() as f:
            original=csv.DictReader(f)
            n=0
            for seed in cfg['seeds']:
                with (args.destination/str(seed)/path.name).open() as copy:
                    for row in csv.DictReader(copy):
                        ref=next(original)
                        assert row.keys()==ref.keys()
                        assert all(row[k]==ref[k] for k in row.keys()-ignore),(name,seed,n)
                        n+=1
            assert next(original,None) is None
        print(name,n,'deterministic rows matched')

if __name__=='__main__':
    main()
