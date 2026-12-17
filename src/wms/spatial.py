"""Causal RGB-D memory. All coordinates are metric, world Z up, camera OpenGL.
The state contains no renderer, ground truth, past frame list or candidate cache.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import struct
import numpy as np

SURF = np.dtype([('p','<f8',3),('t','<i4'),('pixel','<i4'),('error','<f4')])
FREE = np.dtype([('cell','<i4',3),('t','<i4'),('pixel','<i4')])
INDEX = np.dtype([('cell','<i4',3),('t','<i4')])
EPS = .001
HEADER = 64


@dataclass(frozen=True)
class Config:
    radius: float = 2.25
    write: str = 'ball'
    retain: str = 'ball'
    rank: str = 'near'
    points: str = 'last'
    slots: int = 256
    free_slots: int = 1600
    archive: int = 0
    archive_enabled: bool = True  # False reserves identical bytes, but stores no keys.
    reserve: int = 0
    voxel: float = .05
    step: float = .15
    ttl: int = 24
    conflict: bool = True
    guard: float = 0.
    center_row: bool = False
    central_pixel: bool = False

    @property
    def limit(self):
        return HEADER + 36*self.slots + 20*self.free_slots + 16*self.archive

    def __post_init__(self):
        if (self.points not in ('last','oldest','spread') or self.rank not in ('near','movement')
                or any(a not in ('ball','forward','all','movement') for a in (self.write,self.retain))
                or not (0.5<=self.radius<=3 and .08<=self.step<=.18 and .01<=self.voxel<=.2)
                or not 0<=self.guard<=.15 or not isinstance(self.conflict,bool)
                or not isinstance(self.archive_enabled,bool)
                or not isinstance(self.center_row,bool) or not isinstance(self.central_pixel,bool)
                or any(type(v)!=int or not 1<=v<=100000 for v in (self.slots,self.free_slots,self.ttl))
                or type(self.reserve)!=int or not 0<=self.reserve<self.slots
                or self.reserve and self.points=='last'
                or type(self.archive)!=int or not 0<=self.archive<=100000):
            raise ValueError('invalid memory configuration')


@dataclass(frozen=True)
class Body:
    radius: float = .20
    half: float = .30

    def __post_init__(self):
        if not (.18<=self.radius<=.4 and 0<=self.half<=.5):
            raise ValueError('unsupported upright capsule')


@dataclass(frozen=True)
class Observation:
    tick: int
    seconds: float
    depth: np.ndarray
    valid: np.ndarray
    K: np.ndarray
    camera_to_world: np.ndarray
    meters_per_unit: float
    error_m: float
    source: str
    pose_ok: bool


def observe(frame, *, tick, seconds, meters_per_unit, error_m, source, pose_ok):
    """Calibration, reliability and measurement provenance are explicit, never inferred."""
    return Observation(tick,seconds,*(frame.get(k) for k in
                       ('depth','valid','K','camera_to_world')),
                       meters_per_unit,error_m,source,pose_ok)


def _array(a):
    return np.frombuffer(a.tobytes(),dtype=a.dtype)


def _norm2(a):
    return np.einsum('ij,ij->i',a,a)


def _key(cell):
    x,y,z = cell.astype(np.int64).T + 2**20
    if np.any(cell < -2**20) or np.any(cell >= 2**20):
        raise ValueError('coordinate outside local frame')
    return x*2**42+y*2**21+z


def _cells(p,step):
    return np.rint(p/step).astype(np.int32)


def _path(path,eye):
    a = np.asarray(path,dtype=float)
    if (a.ndim!=2 or a.shape[1]!=3 or not 2<=len(a)<=128 or not np.isfinite(a).all()
            or np.linalg.norm(a[0]-eye)>1e-6 or np.max(abs(a[:,2]-eye[2]))>1e-6
            or np.linalg.norm(np.diff(a,axis=0),axis=1).sum()>6):
        raise ValueError('expected a horizontal world polyline <=6 m starting at the camera')
    return a


def distances(p,path,half=0.):
    """Exact point to swept vertical center segment for horizontal line segments."""
    best = np.full(len(p),np.inf)
    for a,b in zip(path,path[1:]):
        v = (b-a)[:2]
        q = p[:,:2]-a[:2]
        if v@v:
            q -= np.clip((q@v)/(v@v),0.,1.)[:,None]*v
        best = np.minimum(best,_norm2(q))
    return np.sqrt(best+np.maximum(abs(p[:,2]-path[0,2])-half,0.)**2)


@lru_cache(maxsize=4)
def _offsets(step,r):
    # Pure lattice template. No camera positions or past observations.
    k = int(np.ceil(r/step))+1
    s = np.arange(-k,k+1,dtype=np.int32)
    z = s[np.abs(s)*step<=1.+step]
    return np.stack(np.meshgrid(s,s,z,indexing='ij'),axis=-1).reshape(-1,3)


def _target_cells(path,body,step):
    size = [body.radius,body.radius,body.radius+body.half]
    lo = np.ceil((path.min(axis=0)-size-1e-10)/step).astype(int)
    hi = np.floor((path.max(axis=0)+size+1e-10)/step).astype(int)
    ranges = [np.arange(i,j+1) for i,j in zip(lo,hi)]
    cell = np.stack(np.meshgrid(*ranges,indexing='ij'),axis=-1).reshape(-1,3)
    return cell[distances(cell*step,path,body.half)<=body.radius+1e-10]


def _validate(obs):
    if obs.pose_ok is not True or not isinstance(obs.source,str) or not obs.source:
        return 'untrusted_pose_or_source'
    if (obs.meters_per_unit is None or not 0<obs.meters_per_unit<=1000 or
            obs.error_m is None or not 0<=obs.error_m<=.05):
        return 'scale_or_error'
    if any(a is None for a in (obs.depth,obs.valid,obs.K,obs.camera_to_world)):
        return 'missing_measurement'
    d,v,k,t = map(np.asarray,(obs.depth,obs.valid,obs.K,obs.camera_to_world))
    if (d.ndim!=2 or v.shape!=d.shape or v.dtype!=bool or not 1<=d.size<=2**22
            or k.shape!=(3,3) or t.shape!=(4,4) or not np.isfinite(k).all()
            or not np.isfinite(t).all() or np.max(np.abs(t[:3,3]))>9000
            or min(k[0,0],k[1,1])<=0 or np.any(k[[0,1],[1,0]]!=0)
            or not np.allclose(k[2],[0,0,1]) or not np.allclose(t[3],[0,0,0,1])
            or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-5)
            or np.linalg.det(t[:3,:3])<=0):
        return 'invalid_calibration'
    return ''


def _frame(obs,cfg):
    K,T = np.asarray(obs.K),np.asarray(obs.camera_to_world)
    eye = T[:3,3]
    d = np.asarray(obs.depth,dtype=float)*obs.meters_per_unit
    ok = obs.valid & np.isfinite(d) & (d>.05) & (d<100)
    if cfg.center_row:
        ok[np.arange(len(d))!=len(d)//2]=False
    h,w = d.shape
    y,x = np.nonzero(ok)
    depth = d[y,x]
    local = np.stack(((x-K[0,2])*depth/K[0,0],(K[1,2]-y)*depth/K[1,1],-depth),axis=1)
    points = local@T[:3,:3].T+eye
    surface = np.empty(len(points),SURF)
    surface['p'],surface['pixel'] = points,y*w+x
    surface['error'],surface['t'] = obs.error_m,obs.tick

    def project(p):
        q = (p-eye)@T[:3,:3]
        z = -q[:,2]
        u = np.rint(K[0,0]*q[:,0]/np.maximum(z,.05)+K[0,2]).astype(int)
        v = np.rint(-K[1,1]*q[:,1]/np.maximum(z,.05)+K[1,2]).astype(int)
        seen = (z>.05)&(u>=0)&(u<w)&(v>=0)&(v<h)
        pix = np.clip(v*w+u,0,h*w-1)
        valid = seen & ok.ravel()[pix]
        return seen,valid,pix,d.ravel()[pix]-z
    return surface,project


def _cost(points,paths):
    return np.minimum.reduce([distances(points,p) for p in paths])


def equal_volume_radius(radius, length):
    """Radius of a straight swept ball with the original sphere's volume."""
    if not (np.isfinite(radius) and np.isfinite(length) and radius > 0 and length >= 0):
        raise ValueError('invalid swept domain')
    lo, hi = 0., radius
    for _ in range(54):
        mid = (lo + hi) / 2
        if 4 * mid**3 + 3 * length * mid**2 < 4 * radius**3:
            lo = mid
        else:
            hi = mid
    return hi


def _domain(p,eye,style,cfg,paths):
    if style=='all':
        return _norm2(p-eye)<=3**2
    if style=='ball':
        return _norm2(p-eye)<=cfg.radius**2
    if style=='forward':
        paths = [np.array([eye,eye+[1,0,0]])]
    return (_cost(p,paths)<=cfg.radius-1) | (_norm2(p-eye)<=1.25**2)


def _rank(p,eye,paths,rule):
    return _cost(p,paths)**2 if rule=='movement' else _norm2(p-eye)


def first_entry(points, eye, paths, surface):
    """Infimum of forward displacement to intersect a capsule on any given ray."""
    relative = points - eye
    vertical = np.maximum(np.abs(relative[:, 2]) - Body.half, 0.)
    radius = Body.radius - EPS if surface else Body.radius + 1e-10
    first = np.full(len(points), np.inf)
    for path in paths:
        direction = (path[-1] - eye)[:2]
        length = np.linalg.norm(direction)
        if len(path) != 2 or not length:
            raise ValueError('prefix ranking requires nonzero straight directions')
        x, y = direction / length
        along = relative[:, 0] * x + relative[:, 1] * y
        lateral = relative[:, 1] * x - relative[:, 0] * y
        square = radius**2 - (lateral**2 + vertical**2)
        offset = np.sqrt(np.maximum(square, 0.))
        valid = ((square > 0) & (along + offset > 0) if surface else
                 (square >= 0) & (along + offset >= 0))
        first = np.minimum(first, np.where(valid, np.maximum(along - offset, 0.), np.inf))
    return first


def _compress(s,eye,paths,cfg,prefix=False):
    ids = _key(_cells(s['p'],cfg.voxel))
    # New observations precede older ones in each cell, ties by pixel.
    if cfg.central_pixel:
        offset = _norm2(s['p']-_cells(s['p'],cfg.voxel)*cfg.voxel)
        order = np.lexsort((s['pixel'],offset,-s['t'],ids))
    else:
        order = np.lexsort((s['pixel'],-s['t'],ids))
    _,first,inverse = np.unique(ids[order],return_index=True,return_inverse=True)
    primary = order[first]
    rank = _rank(s['p'][primary],eye,paths,cfg.rank)
    keys = (ids[primary], rank)
    if prefix:
        keys += (first_entry(s['p'][primary], eye, paths, True),)
    ranked = np.lexsort(keys)
    chosen = primary[ranked[:cfg.slots-cfg.reserve]]
    spare = cfg.slots-len(chosen)
    if spare and cfg.points!='last':
        group = inverse.ravel()
        distance = _norm2(s['p'][order]-s['p'][primary[group]])
        old = np.flatnonzero((distance>0)&(s['t'][order]<s['t'][primary[group]]))
        old = old[np.isin(group[old],ranked[:len(chosen)])]
        score = s['t'][order[old]] if cfg.points=='oldest' else -distance[old]
        seq = old[np.lexsort((s['t'][order[old]],score,group[old]))]
        _,ix = np.unique(group[seq],return_index=True)
        top = seq[ix]
        limit = min(spare,cfg.reserve) if cfg.reserve else spare
        extra = top[np.lexsort((group[top],-distance[top]))[:limit]]
        fill = primary[ranked[len(chosen):len(chosen)+spare-len(extra)]]
        chosen = np.r_[chosen,fill,order[extra]]
        secondary = len(extra)
    else:
        secondary = 0
    return s[chosen],secondary,len(primary)-len(chosen)+secondary


@dataclass(frozen=True)
class Snapshot:
    config: Config
    tick: int
    seconds: float
    origin: tuple
    surface: np.ndarray
    free: np.ndarray
    index: np.ndarray
    reason: str = ''

    @property
    def payload(self):
        return HEADER+sum(a.nbytes for a in (self.surface,self.free,self.index))

    def digest(self):
        h = hashlib.sha256(repr((self.config,self.tick,self.seconds,self.origin,self.reason)).encode())
        for a in (self.surface,self.free,self.index):
            h.update(struct.pack('<Q',len(a)))
            h.update(a.tobytes())
        return h.hexdigest()

    def query(self,cid,path,body=Body(),*,prune=False):
        return self._query(cid, path, body, prune, None)

    def _query(self, cid, path, body, prune, count_missing):
        """Use the same geometric decision for packed and decoded free cells."""
        base = dict(candidate=str(cid),tick=self.tick,seconds=self.seconds,
                    physical=None,sufficient=False,decision='UNKNOWN',gap=None,
                    source=None,missing=None,required=None,index_hits=0,reason=self.reason)
        if self.reason:
            return base
        a = _path(path,np.asarray(self.origin))
        needed = _target_cells(a,body,self.config.step)
        if count_missing is None:
            available = _key(self.free['cell'])
            missing = int((~np.isin(_key(needed),available)).sum())
        else:
            missing = count_missing(needed)
        base.update(required=len(needed),missing=missing)
        if len(self.index):
            h = distances(self.index['cell']*.25,a,body.half)<=body.radius+np.sqrt(3)*.125
            base['index_hits']=int(h.sum())
        if len(self.surface):
            p = self.surface['p']
            if prune:
                # Distance to enclosing AABB is a lower bound. Never infer a free path from it.
                extent = np.array([0.,0.,body.half])
                lo,hi = a.min(axis=0)-extent,a.max(axis=0)+extent
                bound = np.sqrt(_norm2(np.maximum(0.,np.maximum(lo-p,p-hi))))
                witness = int(bound.argmin())
                best = distances(p[witness:witness+1],a,body.half)[0]
                keep = np.flatnonzero(bound<=best+1e-10)
                gaps = distances(p[keep],a,body.half)-body.radius
                j = int(np.argmin(gaps))
                v = self.surface[keep[j]]
            else:
                gaps = distances(p,a,body.half)-body.radius
                j = int(np.argmin(gaps))
                v = self.surface[j]
            gap = float(gaps[j])
            status = 'PENETRATION' if gap < -EPS else 'CONTACT' if gap<=EPS else 'FREE'
            base.update(physical=status,gap=gap,source=dict(tick=int(v['t']),pixel=int(v['pixel']),
                        xyz=v['p'].tolist(),error_m=float(v['error'])))
            if status=='PENETRATION':
                return dict(base,decision='REJECT',sufficient=True,reason='measured_surface')
            if self.config.guard>0 and gap<=self.config.guard+v['error']:
                return dict(base,reason='uncertain_boundary')
        # A complete set of sampled centres cannot provide a surface witness.
        if not len(self.surface):
            return dict(base,reason='no_surface_witness')
        if not len(needed) or missing or base['index_hits']:
            return dict(base,reason='missing_coverage' if missing else 'archive_or_empty')
        return dict(base,sufficient=True,decision='PASS',reason='sampled_free')


def _empty(cfg,t,seconds,origin,reason):
    return Snapshot(cfg,t,seconds,tuple(origin),*(_array(np.empty(0,d)) for d in (SURF,FREE,INDEX)),reason)


class SpatialMemory:
    def __init__(self,config=Config()):
        self.cfg = config
        self._state = _empty(config,-1,-1.,(0.,0.,0.),'no_observation')
        self._next = None

    def snapshot(self):
        return self._state

    def commit(self,action_id,executed):
        """Acknowledge actual body motion. Candidates never call this method."""
        if self._state.tick<0 or self._next is not None or not str(action_id):
            raise ValueError('invalid or duplicate commit')
        a = np.asarray(executed,dtype=float)
        if a.ndim!=2 or a.shape[1]!=3 or not 2<=len(a)<=1024 or not np.isfinite(a).all():
            raise ValueError('invalid executed positions')
        if not self._state.reason and np.linalg.norm(a[0]-self._state.origin)>1e-5:
            raise ValueError('actual motion must start at current pose')
        self._next = tuple(float(x) for x in a[-1])
        return dict(action_id=str(action_id),tick=self._state.tick,executed=a.tolist())

    def update(self,obs,offers=None,*,domain_path=None,rank=None,radius=None,
               prefix_surface=False,prefix_free=False):
        """Domain and compression are separate interventions for this tick only."""
        cfg = self.cfg if rank is None else replace(self.cfg, rank=rank)
        if radius is not None:
            cfg = replace(cfg, radius=radius)
        if (prefix_surface or prefix_free) and (cfg.rank != 'movement' or cfg.points != 'last'):
            raise ValueError('prefix ranking requires movement and last-point compression')
        old = self._state
        if (type(obs.tick)!=int or obs.tick!=old.tick+1 or obs.tick>=2**31-1
                or not np.isfinite(obs.seconds) or obs.seconds<0 or obs.seconds<=old.seconds
                or (old.tick>=0 and self._next is None)):
            raise ValueError('require increasing time, consecutive ticks and one actual commit')
        error = _validate(obs)
        eye = np.zeros(3) if error else np.asarray(obs.camera_to_world,dtype=float)[:3,3].copy()
        if not error and self._next is not None and np.linalg.norm(eye-self._next)>.05:
            error='pose_discontinuity'
        if error:
            self._state=_empty(cfg,obs.tick,obs.seconds,eye,error)
            self._next=None
            return dict(tick=obs.tick,invalid=error,payload=HEADER)
        paths = [_path(p,eye) for p in (offers or {}).values()]
        if not paths:
            paths = [np.array([eye,eye])]
        span = cfg.radius if cfg.write == 'ball' else 3.
        if domain_path is not None:
            segment = _path(domain_path, eye)
            if len(segment) != 2 or cfg.write != 'ball' or cfg.retain != 'ball':
                raise ValueError('sweep requires a single segment and shared ball domain')
            length = float(np.linalg.norm(segment[1] - eye))
            radius = equal_volume_radius(cfg.radius, length)
            span = length + radius
            if span > 3.:
                raise ValueError('equal volume sweep exceeds sensor range')

        def eligible(points, style):
            if domain_path is None:
                return _domain(points, eye, style, cfg, paths)
            return distances(points, segment) <= radius

        visible,project = _frame(obs,cfg)
        if not len(visible):
            self._state=_empty(cfg,obs.tick,obs.seconds,eye,'no_valid_depth')
            self._next=None
            return dict(tick=obs.tick,invalid='no_valid_depth',payload=HEADER)
        # The fixed 3 m sensor window bounds even the broadest arm.
        visible = visible[_norm2(visible['p']-eye)<=9]
        accepted = visible[eligible(visible['p'], cfg.write)]
        cell = _offsets(cfg.step,span)+_cells(eye,cfg.step)
        p = cell*cfg.step
        cell = cell[eligible(p, cfg.write)&(_norm2(p-eye)<=9)]
        _,ok,pix,delta = project(cell*cfg.step)
        supported = ok & (delta>=.01+obs.error_m)
        fresh = np.empty(int(supported.sum()),FREE)
        fresh['cell'],fresh['pixel'],fresh['t'] = cell[supported],pix[supported],obs.tick
        s,f = old.surface,old.free
        seen,ok,_,diff = project(s['p'])
        denied = ok & (diff>.03+obs.error_m+s['error']) & cfg.conflict
        expired = obs.tick-s['t']>cfg.ttl
        active = eligible(s['p'], cfg.retain)&(_norm2(s['p']-eye)<=9)
        leaving = s[~active & ~denied & ~expired]
        inside = eligible(accepted['p'], cfg.retain)
        joined = np.concatenate((accepted[inside],s[active&~expired&~denied]))
        surface,secondary,cap = _compress(joined,eye,paths,cfg,prefix_surface)
        fp = f['cell']*cfg.step
        _,valid,_,dif = project(fp)
        blocked = valid & (abs(dif)<.01+obs.error_m) & cfg.conflict
        old_free = eligible(fp, cfg.retain)&(_norm2(fp-eye)<=9)
        alive = obs.tick-f['t']<=cfg.ttl
        new_free = eligible(fresh['cell']*cfg.step, cfg.retain)
        all_free = np.concatenate((fresh[new_free],f[old_free&alive&~blocked]))
        ids,ix = np.unique(_key(all_free['cell']),return_index=True)
        cost = _rank(all_free['cell'][ix]*cfg.step,eye,paths,cfg.rank)
        keys = (ids, cost)
        if prefix_free:
            keys += (first_entry(all_free['cell'][ix] * cfg.step, eye, paths, False),)
        free = all_free[ix[np.lexsort(keys)[:cfg.free_slots]]]
        free_loss = max(0,len(ids)-cfg.free_slots)
        index = old.index
        verified = 0
        if cfg.archive and cfg.archive_enabled:
            extra = np.empty(len(leaving),INDEX)
            extra['cell'],extra['t'] = _cells(leaving['p'],.25),leaving['t']
            records = np.concatenate((extra,index))
            ids = _key(records['cell'])
            order = np.lexsort((ids,-records['t']))
            _,ix = np.unique(ids[order],return_index=True)
            records = records[order[np.sort(ix)]]
            hit = np.isin(_key(records['cell']),_key(_cells(accepted[inside]['p'],.25)))
            verified = int(hit.sum())
            index = records[~hit & (obs.tick-records['t']<=4*cfg.ttl)][:cfg.archive]
        state=Snapshot(cfg,obs.tick,float(obs.seconds),tuple(eye),*map(_array,(surface,free,index)))
        if state.payload>cfg.limit:
            raise RuntimeError('memory budget violated')
        self._state,self._next = state,None
        return dict(tick=obs.tick,payload=state.payload,surface=len(surface),free=len(free),
                    secondary=secondary,index=len(index),verified=verified,
                    lost_view=int((~seen & active).sum()),outside=len(leaving),
                    invalidated=int(denied.sum()),expired=int(expired.sum()),
                    blocked_free=int(blocked.sum()),free_exit=int((~old_free).sum()),
                    cap_surface=cap,cap_free=free_loss,
                    input_bytes=accepted.nbytes+fresh.nbytes)
