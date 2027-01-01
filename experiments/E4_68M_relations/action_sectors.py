"""Candidate-only geometry. No labels, role, assets or model predictions."""
import numpy as np

from experiments.E4_68F_relations.score import check


def sectors(action):
    x = np.asarray(action, float)
    check(x.ndim == 3 and x.shape[1:] == (34,3) and np.isfinite(x).all(), 'action layout')
    radii = np.linalg.norm(x[..., [0,2]], axis=-1)
    stop = np.arange(34)==1
    check((x[:,1]==0.).all() and (radii[:,~stop] > 1.e-6).all(), 'horizontal bearing')
    angle = np.rad2deg(np.arctan2(x[...,0], x[...,2]))
    bucket = np.floor((angle+22.5)/45.).astype(int)%8
    bucket[:,1] = -1
    return angle, bucket


def anchors(action):
    """Rows are queries, columns are possible anchors. STOP has no bearing."""
    angle, sector = sectors(action)
    d = np.linalg.norm(action[:,:,None]-action[:,None],axis=-1)
    candidate = np.arange(34)>0
    unique = np.linalg.norm(action-action[:,:1],axis=-1)>1.e-6
    single = (d>1.e-6) & candidate & unique[:,None]
    distance = np.abs((angle[:,None]-45.*sector[:,:,None]+180.)%360.-180.)
    band = (distance>23.5) | (sector[:,:,None]<0) | (sector[:,None]<0)
    check(single.any(-1).all() and (single&band).any(-1).all(), 'empty support')
    return d, sector, single, single & band
