from grid import *
import csv
def calc(t,p0,p,v):
    p0=np.clip(p0,1e-12,1-1e-12);p=np.clip(p,1e-12,1-1e-12)
    if t=='P':
        a=2*(v-p0)*(p-p0)
        b=(p-p0)**2
        d=(v-p0)**2-(v-p)**2
    else:
        a=(v-p0)*np.log2((p/(1-p))/(p0/(1-p0)))
        b=p0*np.log2(p0/p)+(1-p0)*np.log2((1-p0)/(1-p))
        d=v*np.log2(p/p0)+(1-v)*np.log2((1-p)/(1-p0))
    np.testing.assert_allclose(a-b,d,atol=1e-11)
    return [float(x.mean()) for x in [a,b,d]]
def main():
    out=R/'account';out.mkdir(exist_ok=False)
    write(out/'plan.json',dict(files={f:sha(DIR/f) for f in ['ACCOUNT.md','account.py']},pre=verify(R/'audit'),confirm=verify(R/'confirm')))
    lines=[]
    for task,seed,key in jobs('PC'):
        with np.load(R/'pred'/(key+'.npz')) as f:pc,loc=f['native'],f['Local']
        with np.load(R/'pred'/f'{task}_Dynamic_{seed}.npz') as f:dyn=f['native']
        v=np.load(R/'reference'/'posterior.npy' if task=='P' else R/'queries'/'answers.npy')
        for i,j in enumerate(K):
            for n,m in [('Dynamic',dyn),('ToLocal',loc)]:
                lines.append(['first',task,seed,j,n,*calc(task,m[i],pc[i],v)])
        x=R/'confirm'
        with np.load(x/'pred'/'all.npz') as z:
            v=np.load(x/'audit'/'reference.npy' if task=='P' else x/'query'/'answers.npy')
            for n in ['Dynamic','ToLocal','LocalFit','LearnedBP']:
                lines.append(['new',task,seed,4,n,*calc(task,z[f'{task}_{n}_{seed}'],z[key],v)])
    with (out/'credit.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['set','train','seed','steps','baseline','alignment','cost','reduction']);w.writerows(lines)
    seal(out)
    for l in lines:
        if l[0]=='new' and l[4] in ['Dynamic','ToLocal']:print(l)
if __name__=='__main__':main()
