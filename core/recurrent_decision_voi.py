"""Binary observations. Each vector is indexed by the same latent state."""
import json
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

def require(ok):
    if not ok:
        raise ValueError("invalid fixture, seal or observation")

def rational(x):
    require(type(x) in (str,int,F))
    try:
        return F(x)
    except ZeroDivisionError as e:
        raise ValueError from e

def validate(c):
    require(set(c)=={'prior','answers','probes','budget'})
    require(type(c['budget']) is int and 0<=c['budget']<=2)
    p=tuple(map(rational,c['prior']))
    require(len(p)>=2 and min(p)>=0 and sum(p)==1)
    require(len(c['answers'])>=2 and 2<=len(c['probes'])<=3)
    for name in [*c['answers'],*c['probes']]:
        require(type(name) is str and name.strip())
    for v in c['answers'].values():
        require(len(v)==len(p))
        tuple(map(rational,v))
    for j in c['probes'].values():
        require(set(j)=={'cost','p1'} and rational(j['cost'])>=0)
        require(len(j['p1'])==len(p) and all(0<=rational(x)<=1 for x in j['p1']))
    return p

def update(p,j,y):
    require(type(y) is int and y in (0,1))
    weights=[a*(F(b) if y else 1-F(b)) for a,b in zip(p,j['p1'],strict=True)]
    mass=sum(weights)
    return mass, tuple(w/mass for w in weights) if mass else None

def values(c,p,left,k,policy='oracle'):
    """Exact Q for oracle. Other policies evaluate their own continuation."""
    require(policy in ('oracle','stop','greedy'))
    q={('STOP',a):sum(w*F(x) for w,x in zip(p,v,strict=True))
       for a,v in sorted(c['answers'].items())}
    if k and policy!='stop':
        for i in sorted(left):
            j=c['probes'][i]
            v=-F(j['cost'])
            for y in (0,1):
                mass,post=update(p,j,y)
                if mass:
                    sub=values(c,post,left-{i},k-1,policy)
                    v+=mass*sub[choose(c,post,left-{i},k-1,policy)]
            q['PROBE',i]=v
    return q

def choose(c,p,left,k,policy):
    # Greedy reconsiders after each draw. Stops precede probes on ties.
    q=values(c,p,left,min(k,1) if policy=='greedy' else k,policy)
    return max(q,key=q.get)

def baseline(c,policy):
    args=c,validate(c),set(c['probes']),c['budget'],policy
    a=choose(*args)
    return a,values(*args)[a]

def digest(b):
    return sha256(b).hexdigest()

def seal(c,key):
    p=validate(c)
    require(set(key)=={'state','outcomes'} and set(key['outcomes'])==set(c['probes']))
    s=key['state']
    require(type(s) is int and 0<=s<len(p) and p[s]>0)
    for i,y in key['outcomes'].items():
        require(update(tuple(F(t==s) for t in range(len(p))),c['probes'][i],y)[0]>0)
    return digest(Path(__file__).read_bytes()+b'\0'+json.dumps([c,key],sort_keys=True,default=str).encode())

def unique(items):
    require(len(dict(items))==len(items))
    return dict(items)

TASK=('Maximize expected final answer utility minus costs paid. Vectors follow prior order. '
      'Each unused probe reveals a bit with state-specific probability p1 of 1. '
      'Bits are independent conditional on state. Each probe costs its listed cost and uses one slot. '
      'Return exactly {"STOP":"answer ID"} or, if slots remain, {"PROBE":"unused probe ID"}.')
def play(c,key,pin,respond):
    """Assessor supplies a fresh-context callback receiving only a JSON string."""
    require(seal(c,key)==pin)
    p=validate(c)
    left=set(c['probes'])
    history=[]
    gaps=[]
    cost=F(0)
    while True:
        k=c['budget']-len(history)
        q=values(c,p,left,k)
        packet=json.dumps(dict(task=TASK,case=c,history=history,slots=k),default=str)
        text=respond(packet)
        try:
            require(type(text) is str)
            obj=json.loads(text,object_pairs_hook=unique)
            require(type(obj) is dict and len(obj)==1)
            a=next(iter(obj.items()))
            require(type(a[1]) is str and a in q)
        except (ValueError,RecursionError):
            return dict(invalid=1,history=history,count=len(history),cost=cost,
                        decisions=gaps,terminal_gap=None,net=None,total_gap=None)
        gap=max(q.values())-q[a]
        gaps.append(dict(action=a,V=max(q.values()),Q=q[a],gap=gap))
        op,i=a
        if op=='STOP':
            return dict(invalid=0,history=history,count=len(history),cost=cost,
                        decisions=gaps,terminal_gap=gap,net=F(c['answers'][i][key['state']])-cost,
                        total_gap=sum(g['gap'] for g in gaps))
        y=key['outcomes'][i]
        j=c['probes'][i]
        _,p=update(p,j,y)
        require(p is not None)
        cost+=F(j['cost'])
        left.remove(i)
        history.append([i,y])
