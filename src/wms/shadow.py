"""Read-only log adapter. This module cannot call a generator or execute a proposal."""
import json

from .spatial import observe, Body, Config, SpatialMemory


def replay(stream, log, config=Config()):
    """Each packet has one real observation, any number of proposals and optional actual motion."""
    memory = SpatialMemory(config)
    for packet in stream:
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
        log.write(json.dumps(dict(episode=packet['episode'],sensor=packet['sensor'],
                    camera=state.origin,snapshot=identity,body=packet['body'],
                    candidates={k:p.tolist() if hasattr(p,'tolist') else p for k,p in options.items()},
                    answers=answers,update=stats,actual=commit),allow_nan=False)+'\n')
    return memory.snapshot()
