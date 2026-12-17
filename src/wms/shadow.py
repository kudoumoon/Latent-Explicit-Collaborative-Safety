"""Read-only log adapter. This module cannot call a generator or execute a proposal."""
import json
import math
import numpy as np

from .spatial import observe, Body, Config, SpatialMemory


def _sensor(fields):
    out = {}
    for key,value in fields.items():
        value = value.item() if isinstance(value,np.generic) else value
        out[key] = None if isinstance(value,float) and not math.isfinite(value) else value
    return out


def replay(stream, log, config=Config()):
    """Each packet has one real observation, any number of proposals and optional actual motion."""
    memory = SpatialMemory(config)
    episode = None
    for packet in stream:
        name = packet['episode']
        if not isinstance(name,str) or not name or (episode is not None and episode!=name):
            raise ValueError('one nonempty episode per replay')
        episode = name
        obs = observe(packet['frame'],**packet['sensor'])
        options = packet['candidates']
        stats = memory.update(obs,packet.get('offers',options))
        state = memory.snapshot()
        identity = state.digest()
        answers = [state.query(k,p,Body(**packet['body'])) for k,p in options.items()]
        if state.digest()!=identity:
            raise RuntimeError('query mutated memory')
        actual = packet.get('actual')
        commit = memory.commit(**actual) if actual is not None else None
        log.write(json.dumps(dict(episode=packet['episode'],sensor=_sensor(packet['sensor']),
                    camera=state.origin,snapshot=identity,body=packet['body'],
                    candidates={k:p.tolist() if hasattr(p,'tolist') else p for k,p in options.items()},
                    answers=answers,update=stats,actual=commit),allow_nan=False)+'\n')
    return memory.snapshot()
