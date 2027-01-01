"""M75. Paired comparisons on the same development units."""
from statistics import mean
from check_reference import require, data


def compare(old, new):
    parts = []
    for a,b in zip(old['groups'], new['groups']):
        require(a[:4] == b[:4], 'group ids')
        denom = 34*a[1]
        parts.append([(a[8]-b[8])/denom,(a[7]+a[8]-b[7]-b[8])/denom,
                      (a[9]-b[9])/denom, b[4]-a[4], b[6]-a[6]])
    for j,d in enumerate(zip(*parts)):
        agg = mean if j<3 else sum
        other = [agg(d[:i]+d[i+1:]) for i in range(len(d))]
        yield tuple(round(x,6) for x in (agg(d),min(other),max(other),sum(x>0 for x in d)))


def flips(p,k):
    s = p['methods'][k]['swaps']
    changes = []
    for region in (0,1):
        loss, rescued, removed, raised = [], [], [], []
        for before, after, case in zip(s['before'], s['after'], p['pairs']):
            h,a,t,b = case
            l,r = before
            x,y = after[region]
            if l>r and x<=y:
                loss.append((h,a))
            if l<=r and x>y:
                rescued.append((h,a))
            if l>=0.>x:
                removed.append((h,a))
            if l<0.<=x:
                raised.append((h,a))
        changes.append([len(loss),len(rescued),len(removed),len(set(removed)),len(raised)])
    return changes


def main():
    p = data('wscore1')
    m = p['methods']
    for key,r in m.items():
        s = r['swaps']
        print(key,'rank,act,exact,strict+',s['history'],s['action'],s['exact'],s['strict'][2],
              round(s['strict'][1],5), 'P,N', flips(p,key))
        print('located, absent',r['located'],r['absent'],'P mass',r['covers'])
    print('positive favours joint. Asset nll, joint nll, Brier, active count, joint hit count')
    for k in m:
        if k != 'joint':
            print(k,*compare(m[k],m['joint']))


if __name__ == '__main__':
    main()
