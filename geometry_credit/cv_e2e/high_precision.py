"""Direct arbitrary-exponent check of the extreme schedules, without rescaling."""
import json,sys,hashlib
from pathlib import Path
import mpmath as mp
from itertools import product
mp.mp.dps=70
m=mp.mpf
here=Path(__file__).resolve().parent
d=m('.001')
prior=json.loads((here/'horizon.json').read_bytes())
minimum=mp.inf;worst=0; count=0
for rec in prior['reset']:
    pol=rec['policy']
    if rec['smallest_final_log_norm']>=-80:continue
    for a,b in product(['.09','.1','.11'],['.99','1','1.01']):
        x,y=m(a),m(b)
        l=m(str(rec['ell']))
        for j in range(100):
            z=d*(x+2*y)
            r=((x-1)**2+(y-1)**2+(z-d)**2)/3
            t=m(str(rec['tau'])) if rec['tau'] else m('.01')*r+m('1e-6')
            def act(v,h):
                if v<=2*h:return (v+2*h*mp.tanh(2*h*v/(3*t)))/3
                sp=(v+2*h)/3
                gap=h*h+v*v/2-((sp-h)**2+(v-sp)**2/2)
                return sp/(1+mp.exp(-gap/t))
            a1=(1+l)*act(x,1)+(1-l)*x
            a2=(1+l)*act(y,1)+(1-l)*y
            e=d*((1+l)*act(z,d)-l*z)
            beta=[0,8*(j==0),10**8*(j%10==0),10**12*(j%2),10**6*r/(1+r)][pol]
            D=2+beta
            det=D*(D+5*d*d)
            x,y=((D+4*d*d)*(a1+e)-2*d*d*(a2+2*e))/det,((D+d*d)*(a2+2*e)-2*d*d*(a1+e))/det
            assert min(x,y)/max(x,y)>=m('.09')/m('1.01')-(j+1)*32*d*d
        minimum=min(minimum,mp.log(max(x,y)))
        def F(v):
            return d*mp.sqrt(2/mp.pi)*mp.exp(-(v/d)**2/2)+v*mp.erf(v/(d*mp.sqrt(2)))
        err=(F(x+y)**2+(F(x-y)-2)**2)/2
        assert err>=1
        worst=max(worst,abs(err-rec['max_mse']))
        count+=1
assert count>0 and worst<m('1e-12')
res=dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases=count,min_log=float(minimum),largest_MSE_delta=float(worst))
print(res)
if len(sys.argv)>1:
    with Path(sys.argv[1]).open('x') as f: json.dump(res,f,indent=1)
else:assert json.loads((here/'precision.json').read_bytes())==res
