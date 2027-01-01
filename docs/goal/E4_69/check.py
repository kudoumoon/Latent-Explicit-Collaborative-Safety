"""Check counts and digests of public development summaries. No private inputs."""
import hashlib
import json
from pathlib import Path


def load(name, digest):
    raw = (Path(__file__).parent/'results'/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(name)
    return json.loads(raw)


def main():
    data = load('aggregate.json', '38e8922c207ef44754d92e3115b55a758569234095906cba44811ec416477da8')
    audit = load('audit.json', '8a438cd1eca45cc872c0802649e47f5f1a02e3c6083d2cd44b0e7107d015437d')
    for f, (methods,pairs) in enumerate(zip(data['groups']['common'],audit['paired'],strict=True)):
        for method, p in pairs.items():
            s = methods[method]
            g = methods['geometry']
            if not (s['tp']+s['fn']==s['fp']+s['tn']==16 and
                    s['fn']-g['fn']==p['geometry_only_block']-p['other_only_block'] and
                    g['fp']-s['fp']==p['geometry_only_free']-p['other_only_free']):
                raise ValueError((f,method))
            print(f,method,s['fn'],s['fp'],p['action_pairs'],p['history_pairs'],s['all_correct'])
    print(audit['same'],audit['registration'])


if __name__ == '__main__':
    main()
