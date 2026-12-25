from blocks import *
def run(x,B):
    G=B.T@B
    lam=.2
    M=np.linalg.inv(G+np.eye(9)*lam)
    cols={}
    def put(k,z):cols.setdefault(k,[]).append(z.copy())
    def sign(a):return np.where(a>=0,1,-1)
    for i in range(0,len(x['m']),128):
        s=slice(i,i+128)
        m=x['m'][s,:,None]
        d=x['d'][s,:len(B),None]
        r=B.T@d
        w0=x['W'][s]
        act=m>0
        w1=M@(r+lam*w0)
        margin=np.where(act,sign(w0)*w1/np.maximum(1e-20,m),np.inf).min(1)
        fixed=((sign(w1)==sign(w0))|~act).all(1)&act.any(1)
        low=fixed&(margin>0)&(margin<.5)
        high=fixed&(margin>=.5)
        put('fixed',fixed);put('low',low);put('high',high)
        put('initial',sign(w0).astype('int8'))
        pred=np.full_like(low,101,dtype=np.int16)
        for j in range(1,99):
            c=1-.5**j
            mask=(margin<c/(1+c))&low&(pred==101)
            pred[mask]=j+2
        put('forecast',pred)
        for mode in ['Full','Reset','Shuffle']:
            w=w0;h=np.zeros_like(w)
            actual=np.full_like(pred,101)
            b0=sign(w0)
            for j in range(100):
                a=w-h
                t=sign(a)*m
                if mode=='Full':
                    changed=((sign(a)!=b0)&act).any(1)
                    actual[changed&(actual==101)]=j+1
                if mode!='Reset':
                    h=.5*(t-a)
                    if mode=='Shuffle':h=np.roll(h,1,axis=1)
                w=M@(r+lam*t)
            if mode=='Full':put('actual',actual)
            signed=sign(w)
            put(mode,signed.astype('int8'))
            put(mode+'_energy',((B@(m*signed)-d)**2).sum(1))
            if mode=='Reset':assert ((((signed==b0)|~act).all(1))|~fixed).all()
    return {k:np.concatenate(v) for k,v in cols.items()}
def predict():
    d=ROOT/'hard'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['blocks.py','MECHANISM.md','mechanism.py']},input=verify(ROOT/'queries')))
    x=dict(np.load(ROOT/'queries'/'input.npz'))
    B=geometry()[1]
    for name,K in [('top',B[:8]),('both',B)]:
        print(name,np.linalg.matrix_rank(K),flush=True)
        np.savez(d/(name+'.npz'),**run(x,K))
    seal(d)
def score():
    src=ROOT/'hard'
    digest=verify(src)
    assert get(src/'freeze.json')['input']==verify(ROOT/'queries')
    y=np.load(ROOT/'queries'/'answers.npy')[:,:,None]
    ok=y!=0
    summary={}
    for name in ['top','both']:
        z=dict(np.load(src/(name+'.npz')))
        fixed=z['fixed']
        active=z['low']|z['high']
        groups={'all':np.ones_like(fixed),'fixed':fixed,'low':z['low'],'high':z['high']}
        summary[name]=dict(checks=int(active.sum()),mismatches=int(((z['actual']!=z['forecast'])&active).sum()),
           unclassified=int((fixed&~active).sum()),empty=int((~ok.any(1)).sum())*32,
           exits=int(((z['actual']<=100)&z['low']).sum()))
        wrong={k:(z[k]!=np.sign(y))&ok for k in ['Full','Reset','Shuffle']}
        for k,group in groups.items():
            report=dict(chains=int(group.sum()),bits=int((group[:,None,:]&ok).sum()))
            for meth in wrong:
                m=group[:,None,:]
                report[meth]=dict(miss=int((wrong[meth]&m).sum()),fixed=int((m&wrong['Reset']&~wrong[meth]).sum()),
                                  broken=int((m&~wrong['Reset']&wrong[meth]).sum()),energy=float(z[meth+'_energy'][group].mean()) if group.any() else None)
            summary[name][k]=report
    d=ROOT/'hard_audit'
    d.mkdir(exist_ok=False)
    write(d/'summary.json',dict(src=digest,results=summary))
    seal(d)
    print('PASS',verify(d))
if __name__=='__main__':{'predict':predict,'score':score}[sys.argv[1]]()
