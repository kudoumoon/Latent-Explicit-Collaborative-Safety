"""Public subset verification. It never grants admission or starts an experiment."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys


def digest(b):
    return hashlib.sha256(b).hexdigest()


def verify(d,pins_file):
    pins=json.loads(Path(pins_file).read_bytes())
    path=Path(d)
    manifest=(path/'snapshot_manifest.json').read_bytes()
    assert digest(manifest)==pins['snapshot_hash']
    m=json.loads(manifest)
    assert m['run_id']==path.name
    commit=m['reviewed_commit']
    assert len(commit)==40 and all(c in 'abcdef0123456789' for c in commit)
    n_git=n_public=n_private=0
    for name,h in {**m['files'],**pins['files']}.items():
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        if name.startswith('code/'):
            blob=subprocess.check_output(['git','--no-replace-objects','cat-file','blob',
                                         commit+':'+name[5:]])
            n_git+=1
        elif not (path/name).exists() and (name=='environment_report.json' or name.startswith('raw/')):
            n_private+=1
            continue
        else:
            blob=(path/name).read_bytes()
            n_public+=1
        if digest(blob)!=h:
            raise ValueError(name)
    print(m['experiment_id'],commit,n_git,'sources match Git,',n_public,
          'local files verified,',n_private,'excluded (raw arrays, input records or host inventory)')
    print('Checksum comparison only. Trust still depends on the pins and repository.')


if __name__=='__main__':
    if not __debug__:
        raise ValueError('assertions required')
    verify(*sys.argv[1:])
