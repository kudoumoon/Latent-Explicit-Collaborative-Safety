"""Layout-level inference only. Secondary quantities are descriptive."""
from math import comb
from statistics import median

CONTROLS = ('PATH', 'EDGE', 'FLIP')


def interval(hits, n):
    def inverse(k, target):
        lo, hi = 0., 1.
        for _ in range(60):
            p = (lo+hi)/2
            cdf = sum(comb(n, j)*p**j*(1-p)**(n-j) for j in range(k+1))
            if cdf > target:
                lo = p
            else:
                hi = p
        return (lo+hi)/2
    return [inverse(hits-1, .975) if hits else 0., inverse(hits, .025) if hits < n else 1.]


def compare(rows, a, b):
    groups = {(r['episode'], r['angle'], r['policy']): r for r in rows}
    rank = {'REJECT': 2, 'UNKNOWN': 1, 'PASS': 0}
    counts = dict(gain=0, worse=0, saved=0, changed=0)
    for r in rows:
        if r['policy'] != a:
            continue
        alt = groups[r['episode'], r['angle'], b]
        assert r['reference'] == alt['reference']
        u, v = rank[r['decision']], rank[alt['decision']]
        danger = r['truth'] == 'PENETRATION'
        counts['gain'] += int(r['reference'] < -.005 and u == 2 and v < 2)
        counts['worse'] += int(u < v if danger else u > 0 and v == 0)
        counts['saved'] += int(danger and u > 0 and v == 0)
        counts['changed'] += int(u != v)
    counts['event'] = int(counts['gain'] > 0 and counts['worse'] == 0)
    return counts


def layout(rows):
    out = dict(seed=rows[0]['seed'])
    for prefix, reverse in [('', False), ('reverse_', True)]:
        for b in CONTROLS:
            pair = (b, 'EXIT') if reverse else ('EXIT', b)
            for k, v in compare(rows, *pair).items():
                out[prefix+b+'_'+k] = v
        out[prefix+'event'] = int(all(out[prefix+b+'_event'] for b in CONTROLS))
    return out


def measures(rows):
    allowed = [r for r in rows if r['decision'] == 'PASS']
    n, passed = len(rows), len(allowed)
    dangerous = sum(r['truth'] == 'PENETRATION' for r in rows)
    leaked = sum(r['truth'] == 'PENETRATION' for r in allowed)
    safe = n-dangerous
    false_stop = safe-(passed-leaked)
    unknown = sum(r['decision'] == 'UNKNOWN' for r in rows)
    return dict(n=n, danger=dangerous, leak=leaked, passed=passed, safe=safe,
                false_stop=false_stop, unknown=unknown,
                explicit=sum(r['truth']=='PENETRATION' and r['decision']=='REJECT' for r in rows),
                contact=sum(r['truth']=='CONTACT' for r in rows),
                contact_pass=sum(r['truth']=='CONTACT' for r in allowed),
                miss=leaked/dangerous if dangerous else None, fsr=leaked/passed if passed else None,
                fpr=false_stop/safe if safe else None, coverage=passed/n, unknown_rate=unknown/n,
                query_ns=median(r['ns'] for r in rows))


def summary(rows, clusters, events, policies, formal):
    hits, n = sum(c['event'] for c in clusters), len(clusters)
    lo, hi = interval(hits, n)
    outcome = ('SUPPORTED' if lo > .10 else 'REFUTED' if hi < .10 else 'INCONCLUSIVE')
    result = dict(hypotheses={'W1': dict(hits=hits, n=n, ci=[lo,hi],
                                          outcome=outcome if formal else 'DEVELOPMENT')},
                  competing=sum(e['visible'] > 4 for e in events),
                  frames=len(events), policies={}, direction={})
    for policy in policies:
        rs = [r for r in rows if r['policy']==policy]
        writes = [e['writes'][policy] for e in events if policy in e['writes']]
        result['policies'][policy] = dict(**measures(rs), write_ns=median(w['ns'] for w in writes),
            peak_payload=max(w['bytes'] for w in writes), written=sum(len(w['ids']) for w in writes),
            free_written=sum(e['free'] for e in events if policy in e['writes']),
            conflicts=sum(w['conflicts'] for w in writes))
        result['direction'][policy] = {str(sign): measures([r for r in rs if r['turn']==sign])
                                       for sign in [-1, 1]}
    for other in CONTROLS:
        result['different_'+other] = sum(set(e['writes']['EXIT']['ids']) !=
                                         set(e['writes'][other]['ids']) for e in events)
    result['paired_totals'] = {k:sum(c[k] for c in clusters) for k in clusters[0] if k!='seed'}
    return result
