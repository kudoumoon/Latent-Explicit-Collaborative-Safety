"""Two actual poses, two hypothetical paths, one read-only stream. NumPy only."""
import json
import sys
from pathlib import Path
import numpy as np
from wms.shadow import replay
from wms.spatial import Config


def packets():
    for t,x in enumerate((-.6,0.)):
        eye = [x,0.,1.]
        frame = dict(depth=np.full((60,80),.9-x),valid=np.ones((60,80),bool),
                     K=np.array([[38.,0,40],[0,38.,29],[0,0,1.]]),
                     camera_to_world=np.array([[0.,0,-1,x],[-1,0,0,0],[0,1,0,1],[0,0,0,1]]))
        sensor = dict(tick=t,seconds=.2*t,source='simulated_plane',meters_per_unit=1.,
                      error_m=0.,pose_ok=True)
        actual = dict(action_id='observed_0',executed=[eye,[0.,0.,1.]]) if t==0 else None
        yield dict(episode='demo',sensor=sensor,frame=frame,body=dict(radius=.2,half=.30),
                   candidates=dict(short=[eye,[x+.30,0.,1.]],long=[eye,[x+.85,0.,1.]]),actual=actual)


if __name__=='__main__':
    config = Config(**json.loads(Path(sys.argv[1]).read_text())) if len(sys.argv)>1 else Config()
    replay(packets(),sys.stdout,config)
