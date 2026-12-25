"""Interval arithmetic on a neighbourhood of the two-basis start."""
from mpmath import iv
iv.dps=40
def interval(x):return iv.mpf(str(x))
def inside(v,lo,hi):assert v>interval(lo) and v<interval(hi),(v,lo,hi)
def tanh(x):
    y=iv.exp(2*x)
    return (y-1)/(y+1)
c=iv.cos(iv.pi/16);s=iv.cos(3*iv.pi/16)
A=1/iv.mpf(8)+c*c/4;D=1/iv.mpf(8)+s*s/4;C=c*s/4
det=A*D-C*C
r=A*interval(1.5)-C/20;v=C*interval(1.5)-D/20
inside(A,.36548,.36549);inside(D,.29783,.29784);inside(C,.20387,.20388)
inside(det,.06728,.06730);inside(r,.53802,.53805);inside(v,.29091,.29093)
for T,b,l,h in [(.1,.05,.9999,.462),(.2,.35,.9998,.941)]:
    assert tanh(interval(.95)/interval(T))>interval(l)
    assert tanh(interval(b)/interval(T))>interval(h)
    assert r+D*interval(l)+C*interval(h)-interval(.95)*(A+D)>0
    f=v-A*interval(h)-C*interval(l)+interval(b)*(A+D)
    if T==.1:assert f<interval(-.048)
    else:
        assert f<0
        assert interval(.3)*det+f/5+(interval(b)-interval(h))/25<interval(-.008)
lam=interval(.2);g=interval(.49)
den=det+(A+D)*lam+lam**2
a=((D+lam)*r-C*v)/den;b=((A+lam)*v-C*r)/den
m=(D+lam)*lam/den;n=-C*lam/den;p=(A+lam)*lam/den
inside(a,.8690,.8692);inside(b,.2284,.2286)
inside(m-g,-.0751,0);inside(n,-.17,0);inside(p-g,-.0188,0)
delta=iv.mpf(['-0.000001','0.000001'])
x,y=1+delta,-1+delta
for step,(lo,hi) in enumerate([(-.413,-.412),(-.126,-.124),(.012,.014)],1):
    u=tanh(10*x);t=tanh(10*y)
    x,y=a+g*x+(m-g)*u+n*t,b+g*y+n*u+(p-g)*t
    inside(y,lo,hi)
    print(step,y)
inside(x,1.75,1.77)
print('PASS')
