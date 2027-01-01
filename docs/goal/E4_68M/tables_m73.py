"""Selected M73 quantities on identical fold-excluded actions."""
from check_event_scale import STAGES, difference, verify
from check_event_field import summary
from check_reference import RESULTS, require
import json


def strict(p, key):
    good = [i for i, b in enumerate(p['alternates']) if b >= 0]
    indices = [i for i, (_, a, b) in enumerate(p['sites']) if a and b]
    require(len(indices) == 55, 'joint coverage')
    cells = p['pairs'][key]['cells']
    def margin(u):
        (a, b), (c, d) = u
        return a-max(abs(b), abs(c), abs(d))
    return summary([margin(cells[i][2]) for i in indices], [p['group'][good[i]] for i in indices])


def audit_changes(t):
    from check_reference import data
    events = data('pipescore1')['events'].values()
    addr = {h:(r['component'], r['family']) for r in events for h in r['histories']}
    require(len(addr) == 162, 'histories')
    for key in ('scale', 'teaching'):
        parts = {c:0 for c, _ in addr.values()}
        families = {f:0 for _, f in addr.values()}
        for j, sign in [('on', 1), ('off', -1)]:
            ch = t[key][j]
            require(len(ch['rows']) == sum(ch['total'][:2]), key)
            for h, a, x, y in ch['rows']:
                require(int(y >= 0.)-int(x >= 0.) == sign, 'direction')
                c, f = addr[h]
                parts[c] += sign
                families[f] += sign
        d = list(parts.values())
        print(key, families, 'up down equal / deletion', sum(x>0 for x in d), sum(x<0 for x in d),
              d.count(0), sum(d)-max(d), sum(d)-min(d))


def main():
    t = json.loads((RESULTS/'M73_transitions.json').read_bytes())
    audit_changes(t)
    for name, size in zip(STAGES, [39, 73, 162]):
        p = verify(name, size)
        whole = p['curves']['whole']['methods']
        print(name, 'alert, false free, false contact, 2 losses, history, top, joint, strict+, strict macro')
        for k, w in p['paths'].items():
            r = whole[k]
            require([a+b for a, b in zip(t[name][k]['original'], t[name][k]['extended'])] ==
                    r['alarm'], k)
            s = strict(p, k) if 'cells' in p['pairs'][k] else None
            print(k, sum(r['alarm'][:2]), *r['alarm'][3:], *(round(x, 6) for x in r['overall']),
                  w['rank'], w.get('actual'), w.get('actual_alarm'),
                  [s[2], round(s[1], 5)] if s is not None else '')
        print('full minus plain (positive favours plain)', *difference(whole['full'], whole['plain']))
        print('outside full', p['transfer']['panel']['full']['history'], p['transfer']['micron']['full'],
              p['transfer']['panel']['full']['quota'])


if __name__ == '__main__':
    main()
