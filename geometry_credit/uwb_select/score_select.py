from select_core import *
from bench_select import INTER
STAGES=['freeze','build','pre','train','plan','inputs','times','pred']
def ms(x):return (x*x).mean(-1)
def score():
    guard()
    ids={n:verify(R/n) for n in STAGES}
    plan=get(R/'plan/dev.json');tm=get(R/'times/lock.json')
    assert plan['script']==sha(H/'bench_select.py')
    a=dict(np.load(R/'inputs/data.npz'));P=dict(np.load(R/'pred/raw.npz'));C=dict(np.load(R/'pred/intervene.npz'))
    y=labels(a)
    assert len(P)==len(keys()) and np.isfinite(y).all()
    ix=[np.flatnonzero(a['route']==j) for j in range(4)]
    def means(v):return np.array([v[i].mean() for i in ix])
    def stats(v):
        mu,lo,hi=audit.resample(a,v);z=means(v)
        assert abs(mu-z.mean())<1e-10
        return dict(mean=mu,lo=lo,hi=hi,**dict(zip(TEST,z)),**{'omit_'+nm:(z.sum()-x)/3 for nm,x in zip(TEST,z)})
    curves={};diff=[];per={};deploy=[];selected={};effective=[];traces=[]
    for tag,z in P.items():
        m=ms(z-y);per[tag]=m
        t=tm['us'][tag];lo,mid,hi=np.percentile(t,[10,50,90])
        curves[tag]=dict(tag=tag,cm=100*np.sqrt(means(m).mean()),us=mid,p10=lo,p90=hi,dev_us=np.median(plan['us'][tag]),dev_cm=plan['dev_cm'][tag],
                         simd=plan['modes'][tag],**dict(zip(TEST,100*np.sqrt(means(m)))))
    for row in tm['choices']:
        for policy in ['dev','median','tail']:
            s=row['seed'];b=row['budget'];f=row['family'];tag=row[policy]
            selected[s,b,policy,f]=tag
            point=curves[tag] if tag else {k:None for k in next(iter(curves.values()))}
            deploy.append(dict(seed=s,family=f,budget=b,policy=policy,**point))
    def compare(s,name,left,right,control=False):
        if not left or not right:return
        dic=C if control else P
        v=dic[left];z=dic[right];delta=v-z
        gain=ms(z-y)-ms(v-y)
        alignment=2*((y-z)*delta).mean(1);energy=ms(delta)
        assert abs(gain-alignment+energy).max()<1e-10
        x=stats(gain)
        diff.append(dict(seed=s,comparison=name,candidate=left,reference=right,
            left_cm=100*np.sqrt(means(ms(v-y)).mean()),right_cm=100*np.sqrt(means(ms(z-y)).mean()),
            pct=x['mean']/means(ms(z-y)).mean()*100,align=means(alignment).mean(),energy=means(energy).mean(),wins=means((gain>1e-12)*1.).mean(),**x))
    for s in SEEDS:
        for b in BUD:
            for pol in ['median','tail','dev']:
                for f in FAMS:
                    if f!='Select':compare(s,f'{pol}_{b}_{f}',selected[s,b,pol,'Select'],selected[s,b,pol,f])
                for f in ['Tie','Solo','Corr','Now']:
                    compare(s,f'{pol}_{b}_{f}-Free',selected[s,b,pol,f],selected[s,b,pol,'Free'])
        for n in ['SF','SV','Tie','Solo','Corr','Now','GN','SG','LM','SC']:
            compare(s,'step8_'+n,key(s,'Select',8),key(s,n,8))
        for nm in INTER[1:]:
            compare(s,'control_'+nm,f'{s}_original',f'{s}_{nm}',True)
        T=C[f'{s}_trace']
        assert T.shape==(7,len(y),8,5,4)
        for j,z in enumerate(T):
            g,h,c,r=z.transpose(3,0,1,2)
            traces.append(dict(seed=s,step=j+1,base=h[0,0,0],gate=g.mean(),std=g.std(),sat_low=(g==0.).mean(),sat_high=(g==1.).mean(),
                raised=(g>h+1e-10).mean(),lowered=(g<h-1e-10).mean(),corr_coef=get(R/'train/history.json')['results'][f'{s}_Select']['weights']['coeff'][j][0]))
        # Restore one station on all eight chains, classify by mean retention across chains.
        feature=(T[-1,:,:,:,0]-T[-1,:,:,:,1]).mean(1)
        gain=np.stack([ms(C[f'{s}_restore{i}']-y)-ms(C[f'{s}_original']-y) for i in range(5)],-1)
        for cls,mask in [('up',feature>1e-10),('down',feature< -1e-10),('all',np.abs(feature)>1e-10)]:
            for sign,sel in [('any',np.ones_like(gain,bool)),('helps',gain>1e-12),('hurts',gain< -1e-12)]:
                z=mask&sel
                part=(gain*z).mean(1)
                effective.append(dict(seed=s,direction=cls,sign=sign,count=int(z.sum()),fraction=means(z.mean(1)).mean(),**stats(part)))
    d=R/'score';d.mkdir()
    for nm,rows in [('curves',list(curves.values())),('deployed',deploy),('contrasts',diff),('station',effective),('gates',traces)]:tab(d/(nm+'.csv'),rows)
    np.save(d/'truth.npy',y);np.savez(d/'errors.npz',**per)
    tests={}
    for name in ['median_1.0_'+n for n in ['Free','GN','LM','Tie','Now','Solo','Corr']]+['control_'+n for n in ['off','rotate','mean','last_mean']]+['step8_'+n for n in ['SF','Now','Solo','Tie']]:
        records=[z for z in diff if z['comparison']==name]
        tests[name]=bool(len(records)==2 and all(z['lo']>0 and (name!='median_1.0_Free' or (z['pct']>=.5 and min(z['omit_'+k] for k in TEST)>0)) for z in records))
    info=dict(stages=ids,script=sha(Path(__file__)),windows=len(y),routes=list(map(len,ix)),tests=tests)
    write(d/'summary.json',info);seal(d)
    print('gates',tests)
if __name__=='__main__':score()
