import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def calibrate(k, width, height):
    """Pixels indexed from zero at centres. Return HY normalized K and edge affine."""
    k = np.array(k, dtype=np.float64)
    require((width,height) in ((832,480),(1280,720)), 'image size')
    centre = np.array([width,height])/2
    require(np.allclose(k[:2,2]+.5, centre, atol=1e-4) and
            np.allclose(k[[0,1],[1,0]],0) and np.allclose(k[2],[0,0,1]) and
            np.all(np.diag(k)>0), 'calibration convention')
    target = np.array([832,480])
    size = np.rint(np.array([width,height])*max(832/width,480/height))
    scale = size/[width,height]
    left = np.rint((size-target)/2)
    edge = np.diag([*scale,1.])
    edge[:2,2] = -left
    pixels = k.copy()
    pixels[:2,2] += .5
    native = edge @ pixels
    model = np.diag([1/832,1/480,1.]) @ native
    require(np.max(abs(native[:2,2]-target/2))<=.50001, 'principal point drift')
    model[:2,2] = .5
    return model, edge, native


def path_cv(pose, times):
    n = len(times)
    require(n in (13,29,45) and pose.shape==(n,4,4), 'temporal extent')
    require(np.allclose(times,np.arange(n)/24,atol=1e-4), '24 Hz')
    p = pose[::4].astype(np.float64)
    rel = np.linalg.inv(p[0]) @ p
    require(np.allclose(p[0] @ rel,p,atol=1e-6) and
            np.allclose(rel[-1] @ np.linalg.inv(rel[-1]),np.eye(4)), 'round trip')
    rel[:,:3,3] *= .4
    return rel
