from settings import *
from itertools import product
B=geometry()[1][:,[0,5]]
G=B.T@B;r=np.array([.22,.16]);S=np.array(list(product([-1.,1.],repeat=2)))
p=np.exp((S@r-.5*(S*(S@G)).sum(1))/.05);p/=p.sum()
u=p@S
C=(S-u).T@(p[:,None]*(S-u))
P=np.linalg.inv(np.eye(2)+4*C)
eig,V=np.linalg.eigh(G)
cross=abs(-.4*V[:,1]@P@V[:,0])
assert .03751<cross<.03754
def step(x,joint):
    residual=np.mean((1-abs(x))**2)+.01
    lam=.005+.2*(residual/1.01)**.3*(residual/.6)**.1
    q=x if joint else 1.4*x
    t=np.tanh(2*q)
    w=np.linalg.solve(G+np.eye(2)*lam,r+lam*t)
    return w+.4*P@(q-t) if joint else w
for e in [1e-2,1e-3,1e-4,1e-5]:
    x=e*V[:,0]
    a,b=[abs(V[:,1]@(step(x,k)-step(-x,k))/(2*e)) for k in [False,True]]
    print(e,a,b)
assert a<1e-8 and abs(b-cross)<1e-8
