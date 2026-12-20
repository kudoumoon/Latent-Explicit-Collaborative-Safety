"""Post hoc algebra on sealed E4.42 evidence, without model access."""
import hashlib
import json
from math import fsum, sqrt
from pathlib import Path

PIN = '944fc6b5a176262d23164d0ef5e23ad8c52c87e4cc3750d7acca3e5cdf29eb02'


def energy_bound(rows):
    size = fsum(x['base'] for x in rows)
    ceiling = fsum(x['token_max'] for x in rows)
    energy = .5*fsum(x['norm'] for x in rows)  # both directions, dose squared .25
    if not size > 0 or not 0 <= ceiling <= size or energy < 0:
        raise ValueError('loss or energy')
    h = min(sqrt(ceiling), sqrt(energy))
    return (2*sqrt(ceiling)*h-h*h)/size


def main():
    data = Path('docs/goal/E4_42/data/pairs.jsonl').read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError('sealed pairs')
    rows = [x for x in map(json.loads, data.splitlines()) if x['stage'] == 'last']
    bounds = []
    for seed in range(41501, 41513):
        group = [x['full'] for x in rows if x['seed'] == seed]
        if len(group) != 16:
            raise ValueError('missing anchor')
        value = energy_bound(group)
        print(seed, f'{value:.10%}')
        bounds.append(value)
    print('equal layouts', f'{fsum(bounds)/len(bounds):.10%}')


if __name__ == '__main__':
    main()
