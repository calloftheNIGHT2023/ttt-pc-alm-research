"""Deterministic full-rank witness, with direct 2x2 solves and no data access."""
import numpy as np
from pathlib import Path
from hashlib import sha256
from scipy.special import expit, erf
from itertools import product
import json,sys
here=Path(__file__).resolve().parent
source=sha256((here/'IDENTIFIABLE.md').read_bytes()).hexdigest()
assert source=='547186a05182d16be66204be1f19246d142a97737bc5b295a6b0bb6c629bf68b'
K=np.array([[1.,0.],[0.,1.],[.001,.002]])
Q=np.array([[1.,1.],[1.,-1.]])
x=np.array([-1.,1.])
y=abs(K@x)[:,None]
Y=abs(Q@x)[:,None]
assert sum(np.allclose(abs(K@u),y.ravel()) for u in product([-1,1],repeat=2))==2
def run(keep,b1,b2,leak,temp):
    w=np.array(list(product(np.linspace(.09,.11,21),np.linspace(.99,1.01,21)))).T
    h=np.zeros((3,w.shape[1]))
    lowest=1.
    for beta in (b1,b2):
        z=K@w
        tau=temp if temp else .01*((abs(z)-y)**2).mean(0)+1e-6
        a=z-keep*h
        def energy(v):return (abs(v)-y)**2+.5*(v-a)**2
        pos=np.maximum(0.,(a+2*y)/3)
        neg=np.minimum(0.,(a-2*y)/3)
        act=neg+(pos-neg)*expit((energy(neg)-energy(pos))/tau)
        h=leak*(keep*h+act-z)
        w=np.linalg.solve(K.T@K+(1+beta)*np.eye(2),K.T@(act+h)+w)
        lowest=min(lowest,w.min())
    v=Q@w
    out=v*erf(v/(.001*np.sqrt(2)))+.001*np.sqrt(2/np.pi)*np.exp(-.5*(v/.001)**2)
    err=((out-Y)**2).mean(0)
    return [float(lowest),float(err.min()),float(err.max())]
ff=run(1,8.,0.,1.,None)
rr=np.array([run(0,b1,b2,l,t) for b1,b2 in product([0.,8.,1000.],[0.,8.,1.e6]) for l,t in [(0.,1.),(.5,.01),(1.,100.),(1.,None)]])
assert ff[2]<.4 and rr[:,0].min()>0 and rr[:,1].min()>=1
res=dict(protocol=source,code=sha256(Path(__file__).read_bytes()).hexdigest(),full_max=ff[2],reset_min_coord=rr[:,0].min(),
         reset_min=rr[:,1].min(),reset_cases=len(rr)*441,full_cases=441)
print(res)
if len(sys.argv)>1:
    with Path(sys.argv[1]).open('x') as f:json.dump(res,f,indent=1)
else:assert json.loads((here/'example.json').read_bytes())==res
