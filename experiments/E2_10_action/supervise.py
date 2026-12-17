"""Supervise the dedicated process group, never signal other jobs."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

def rss(pgid):
    kib=0
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields=stat.read_text().rsplit(')',1)[1].split()
            if int(fields[2])==pgid:
                kib+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')//1024
        except (ProcessLookupError,FileNotFoundError,PermissionError):
            continue
    return kib


if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('test','replicate'):
        raise ValueError('test or replicate')
    env=dict(os.environ,E210_OWNER=str(os.getpid()),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH='src')
    start=time.monotonic()
    p=subprocess.Popen([sys.executable,'-B','experiments/E2_10_action/run.py',sys.argv[1]],
                       env=env,start_new_session=True)
    peak=0
    next_report=0
    try:
        while p.poll() is None:
            elapsed=time.monotonic()-start
            current=rss(p.pid)
            peak=max(peak,current)
            if elapsed>=next_report:
                print('monitor',p.pid,round(elapsed,1),current,'KiB',flush=True)
                next_report=elapsed+15
            if elapsed>=1200 or peak>16*1024**2:
                raise RuntimeError('time or memory limit')
            time.sleep(.2)
        print('group peak sampled KiB',peak,'elapsed',time.monotonic()-start,'exit',p.returncode,flush=True)
        if p.returncode:
            raise SystemExit(p.returncode)
    finally:
        if p.poll()!=0:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
