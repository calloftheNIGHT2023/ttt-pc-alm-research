from core_order import *
def ms(v):return np.mean(v*v,axis=-1)
def parts(pred,z,y):
    e0=pred-y
    out=dict(clean=ms(e0))
    for j,name in enumerate(['','half_']):
        vals=z[j*4:j*4+4]
        b=(vals[0::2]+vals[1::2])*.5-pred
        o=(vals[0::2]-vals[1::2])*.5
        mu=b.mean(0)
        var=ms(o).mean(0)+ms(b-mu).mean(0)
        risk=ms(vals-y).mean(0)
        bias=ms(mu);align=2*(e0*mu).mean(-1)
        even=ms(b).mean(0);energy=even+ms(o).mean(0)
        assert abs(risk-ms(e0)-align-bias-var).max()<1.e-10
        out.update({name+k:v for k,v in dict(var=var,risk=risk,even=even,energy=energy,bias=bias,align=align,odd=ms(o).mean(0)).items()})
        if j==1:out['linear']=4*ms(o).mean(0)
    out['higher']=out['var']-out['linear']
    return out
class Statistics:
    def __init__(self,a):
        self.ix=[];self.W=[]
        gen=np.random.default_rng(1222334)
        for j in range(4):
            ix=np.flatnonzero(a['route']==j)
            _,i=np.unique(a['time'][ix,0]//5,return_inverse=True)
            size=i.max()+1
            pick=gen.integers(0,size,(5000,size))
            hist=np.stack([np.bincount(u,minlength=size) for u in pick])
            A=np.eye(size)[i]
            self.W.append((A,hist.T,(hist@A.sum(0))))
            self.ix.append(ix)
    def means(self,v):
        return np.array([v[i].mean() for i in self.ix])
    def boot(self,v):
        z=self.means(v)
        replicas=np.mean([((v[ix]@A)@H)/n for ix,(A,H,n) in zip(self.ix,self.W)],0)
        left,right=np.percentile(replicas,[2.5,97.5])
        return dict(mean=z.mean(),lo=left,hi=right,**dict(zip(TEST,z)),**{'omit_'+n:(z.sum()-s)/3 for n,s in zip(TEST,z)})
def score():
    guard()
    hashes={n:verify(R/n) for n in ['freeze','pre','train','plan','inputs','times','pred']}
    plan=get(R/'plan/dev.json')
    assert plan['script']==sha(H/'bench_order.py')
    tm=get(R/'times/lock.json')
    a=dict(np.load(R/'inputs/data.npz'));P=dict(np.load(R/'pred/raw.npz'))
    N=dict(np.load(R/'pred/noise.npz'))
    assert len(P)==len(keys()) and set(N)==set(tm['probes'])
    y=labels(TEST,a)
    stats=Statistics(a)
    err={k:ms(z-y) for k,z in P.items()}
    metrics={k:parts(P[k],z,y) for k,z in N.items()}
    curves={}
    for nm,v in err.items():
        p10,t,p90=np.percentile(tm['us'][nm],[10,50,90])
        by=stats.means(v)
        curves[nm]=dict(tag=nm,cm=100*np.sqrt(by.mean()),us=t,p10=p10,p90=p90,dev_cm=plan['dev_cm'][nm],
                        dev_us=np.median(plan['us'][nm]),simd=plan['modes'][nm],**dict(zip(TEST,100*np.sqrt(by))))
    deployed=[];diff=[];noise=[];indices={}
    for r in tm['choices']:
        for crit in ['dev','median','tail']:
            nm=r[crit];indices[r['seed'],r['family'],r['budget'],crit]=nm
            values=curves[nm] if nm else {k:None for k in next(iter(curves.values()))}
            deployed.append(dict(seed=r['seed'],family=r['family'],budget=r['budget'],policy=crit,**values))
    for nm,values in metrics.items():
        for field,v in values.items():
            noise.append(dict(tag=nm,field=field,**stats.boot(v)))
    def compare(s,typ,left,right,probes=False):
        if not left or not right:return
        vals=dict(clean=err[right]-err[left],squared=ms(P[right]-P[left]),cross=2*((P[left]-y)*(P[right]-P[left])).mean(1))
        assert abs(vals['clean']-vals['squared']-vals['cross']).max()<1e-11
        if probes:
            for nm,v in metrics[left].items():vals[nm]=metrics[right][nm]-v
        for name,v in vals.items():
            diff.append(dict(seed=s,comparison=typ,candidate=left,reference=right,field=name,**stats.boot(v)))
    for s in SEEDS:
        for k in [4,8]:
            for l,r in [('SC','VC'),('CV','SV'),('SC','SV'),('SC','SF'),('SC','SN'),('Compact','Free')]:
                compare(s,f'{l}-{r}@{k}',key(s,l,k),key(s,r,k),r in ['VC','SV','SF'])
        for B in BUD:
            for policy in ['median','tail','dev']:
                for fam in list(FAMS)[1:]:
                    l=indices[s,'C',B,policy];r=indices[s,fam,B,policy]
                    compare(s,f'{policy}_{B}_{fam}',l,r,policy=='median' and B==1 and fam in ['Free','GN','LM'])
    gates={}
    def supports(row,omit=False):
        return row['lo']>0 and (not omit or min(row['omit_'+n] for n in TEST)>0)
    for typ in ['SC-VC@8','CV-SV@8','median_1.0_Free','median_1.0_GN','median_1.0_LM']:
        for field in ['clean','var','higher','risk']:
            rows=[r for r in diff if r['field']==field and r['comparison']==typ]
            gates[typ+'/'+field]=len(rows)==2 and all(supports(row,field=='clean' and typ.startswith('median')) for row in rows)
    d=R/'score';d.mkdir()
    tab(d/'curves.csv',list(curves.values()));tab(d/'deployed.csv',deployed);tab(d/'contrasts.csv',diff);tab(d/'probes.csv',noise)
    np.savez(d/'errors.npz',**err)
    np.save(d/'truth.npy',y)
    rec=dict(stages=hashes,script=sha(Path(__file__)),n=len(y),routes=np.bincount(a['route']).tolist(),gates=gates)
    write(d/'summary.json',rec);seal(d)
    print(rec)
if __name__=='__main__':score()
