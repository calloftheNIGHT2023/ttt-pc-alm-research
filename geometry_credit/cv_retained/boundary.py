"""Deterministic check of the analytic witness. No image inputs or optimization."""
import numpy as np
from fractions import Fraction as F
from math import cosh,exp,log
times=[2,4,8,16]
a=sum(1-F(1,3)**t for t in times)/4
c=F(4,5)*sum(1-F(1,3)**(t-1) for t in times)/4
x=np.repeat([.5,1.5,-1.],[32,32,64])
y=np.sign(x)
w0=np.arange(1,17)/1000
w=np.r_[w0,-w0]
h=0.
saved=[]
for j in range(1,101):
    z=x[:,None]*w
    adj=z-h
    d=2*(y[:,None]-adj)/3
    h=d/2
    t=adj+d+h
    w=(x@t)/160
    assert np.max(abs(w-.8))<1e-13
    if j in times:saved.append(2*h.mean(1))
b=y*np.mean(saved,axis=0)
np.testing.assert_allclose(b,float(a)-float(c)*abs(x),rtol=0,atol=1e-13)
P,N=[np.exp(2*b[y==v]).sum() for v in (1,-1)]
assert abs(P/N-cosh(float(c)))<1.e-13
epsilon=1.e-8
t=-.04
def L(p,n):return log(p*exp(t)+epsilon)-log(n*exp(-t)+epsilon)
R=L(P,N)/(-.8*t)
assert R>0
for r in [R/2,2*R]:
    assert (.8*r*t+L(P,N)>0)==(r<R)
    assert .8*r*t+L(64,64)<0
print(float(a),float(c),P,N,R)
