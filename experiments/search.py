"""Independent mixed-domain search inspired by tardigrade foraging and dormancy.
Conceptual source and all protocol choices are documented in README.md.
"""
from collections import Counter
from dataclasses import dataclass, asdict
import numpy as np
from inputs import ROOT, read, require

SPEC = read(ROOT/"space.json")["search"]
LEVELS = tuple(tuple(SPEC[k]) for k in ("kernel1","kernel2","channels"))
def bounds(spec):
    result = []
    for name,scale,precision in (("lr","log",10),("dropout","linear",6)):
        axis = spec[name]
        lo,hi = axis["range"]
        require(axis["scale"]==scale and all(type(x) in (float,int) and np.isfinite(x)
                and round(x,precision)==x for x in (lo,hi)), "Invalid scale or precision: "+name)
        require(0 < lo < hi if name=="lr" else 0 <= lo < hi < 1,"Invalid range: "+name)
        result.append((float(lo),float(hi)))
    return result


for i,v in enumerate(LEVELS):
    require(len(v)>=2 and tuple(sorted(set(v)))==v and
            all(type(n)==int and n>0 and (i==2 or n%2==1) for n in v),"Invalid discrete axis")
(LR0,LR1),(P0,P1) = bounds(SPEC)
LOG0,LOG1 = np.log10([LR0,LR1])
N = 12
UPDATES = 8
SEARCH_SEEDS = tuple(101*i for i in range(1,13))
from settings import SCREEN, EXTRA, TRAIN_SEEDS
TOP = 3
METHODS = ("toa","random")


@dataclass(frozen=True)
class Config:
    k1: int
    k2: int
    channels: int
    lr: float
    dropout: float

    def values(self):
        return asdict(self)


def decode(x):
    u = np.asarray(x,dtype=float)
    require(u.shape==(5,) and np.isfinite(u).all() and np.all((u>=0)&(u<=1)), "Invalid position")
    discrete = [v[min(int(t*len(v)),len(v)-1)] for t,v in zip(u,LEVELS)]
    return Config(*discrete,round(float(10**(LOG0+(LOG1-LOG0)*u[3])),10),
                  round(float(P0+(P1-P0)*u[4]),6))


def encode(c):
    centers = [(v.index(a)+.5)/len(v) for a,v in zip((c.k1,c.k2,c.channels),LEVELS)]
    return np.clip(np.array(centers+[(np.log10(c.lr)-LOG0)/(LOG1-LOG0),(c.dropout-P0)/(P1-P0)]),0,1)


def reflect(x):
    return 1-np.abs(np.asarray(x)%2-1)


def distinct(propose,seen,rng,attempts=None):
    for attempt in range(100):
        point,action = propose() if attempt<8 else (rng.random(5),"refill")
        if attempts is not None:
            attempts[action] += 1
        c = decode(reflect(point))
        if c not in seen:
            seen.add(c)
            return c,action,attempt
    raise RuntimeError("Unable to refill unique configurations")


def initial(outer,seed,attempts=None):
    rng = np.random.default_rng([seed,int(outer[-2:]),0])
    seen = set()
    return [distinct(lambda:(rng.random(5),"shared"),seen,rng,attempts) for _ in range(N)]


def adjacent(x,rng):
    y = x.copy()
    j = int(rng.integers(3))
    step = 1/len(LEVELS[j])
    direction = rng.choice([-1,1])
    if not 0 < y[j]+direction*step < 1:
        direction *= -1
    y[j] += direction*step
    return y


class Population:
    """Synchronous rounds. Each agent proposes exactly one distinct candidate."""
    def __init__(self,outer,seed,method):
        require(method in METHODS,"Unknown method")
        self.method = method
        self.rng = np.random.default_rng([seed,int(outer[-2:]),1+METHODS.index(method)])
        self.attempts = Counter()
        self.batch = initial(outer,seed,self.attempts)
        self.seen = {b[0] for b in self.batch}
        self.round = 0
        self.elite = [None]*N
        self.scores = np.full(N,np.inf)
        self.hunger = np.zeros(N,dtype=int)
        self.idle = 0
        self.awaiting = True

    def tell(self,values):
        scores = np.asarray(values,dtype=float)
        require(self.awaiting and scores.shape==(N,) and np.isfinite(scores).all()
                and (scores>=0).all(),"Incomplete or invalid generation")
        old = self.scores.min()
        for i,(c,_,_) in enumerate(self.batch):
            if scores[i]<self.scores[i]:
                self.elite[i] = c
                self.scores[i] = scores[i]
                self.hunger[i] = 0
            else:
                self.hunger[i] += 1
        self.idle = 0 if self.scores.min()<old else self.idle+1
        self.awaiting = False

    def advance(self):
        require(not self.awaiting and self.round<UPDATES,"Unexpected advance")
        self.round += 1
        rng = self.rng
        rank = self.scores.argsort(kind="stable")
        pos = np.stack([encode(c) for c in self.elite])
        lead = pos[rank[0]]
        radius = .25*(1-self.round/UPDATES)+.025

        def propose(i):
            if self.method=="random":
                return rng.random(5),"uniform"
            if self.idle>=2 and i==rank[-1]:
                return rng.random(5),"restart"
            if i==rank[0]:
                # Keep structure for local refinement or move by one actual discrete level.
                y = lead.copy() if rng.random()<.5 else adjacent(lead,rng)
                y[3:] += rng.normal(size=2)*radius/2
                return y,"local"
            h = min(self.hunger[i],2)/2
            if rng.random()<.2+.4*h:
                offset = np.clip(rng.standard_cauchy(5),-3,3)
                return pos[i]+radius*(1+h)*offset,"forage"
            partner = pos[rng.choice(rank[:2])]
            y = (pos[i]+lead+partner)/3 + rng.normal(size=5)*radius/2
            if rng.random()<.5:
                y[3:] = pos[i,3:] + rng.normal(size=2)*radius/4
                y[:3] = pos[i,:3]
                return adjacent(y,rng),"neighbor"
            return y,"cooperate"

        self.attempts.clear()
        self.batch = [distinct(lambda:propose(i),self.seen,rng,self.attempts) for i in range(N)]
        self.awaiting = True
        return self.batch

