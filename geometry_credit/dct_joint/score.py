from settings import *
from audit_dct import pack,unpack,totals,average
import csv
FIELDS='n bits err mse post omega beta mix p1 p4 p100 U4 U100 eq100 J4 J100 Jchain Jtime Jpost clip collapse25 hi n_hi low n_low fix breakage geom geom_n corr4 corr100 errmix'.split()
def summary(a):
    t=a.sum(0)
    out={k:float(x/t[0]) for k,x in zip(FIELDS,t)}
    out['mse']=float(t[3]/len(a));out['n']=int(t[0])
    for n,d in [('hi','n_hi'),('low','n_low'),('geom','geom_n')]:
        out[n]=float(t[FIELDS.index(n)]/max(1,t[FIELDS.index(d)]))
        out[d]=int(t[FIELDS.index(d)])
    return out
def measure(z,y):
    ok=y!=0;truth=y>0
    data,err=totals(z['p'],y)
    def rows(v):return (ok*v).sum(1)
    def loss(p):return -np.log2(np.maximum(1.e-15,np.where(truth,p,1-p)))
    if 'p4' not in z:
        out=np.zeros((len(y),len(FIELDS)));out[:,:4]=data;out[:,4]=data[:,1]
        return out
    b=z['beta'];o=z['omega'];mix=z['mix']
    np.testing.assert_allclose(mix,(1-b)*z['p100']+b*z['p4'],atol=1e-12,rtol=0.)
    np.testing.assert_allclose(z['p'],((1-o)*mix+o*z['post']).clip(1e-6,1-1e-6),atol=1e-12,rtol=0.)
    def chain(j):
        f=z['z'+j];a=z['a'+j]
        np.testing.assert_allclose(a.sum(1),1,atol=1e-12,rtol=0.)
        p=(f*a[:,None]).sum(2)
        np.testing.assert_allclose(p.clip(1e-6,1-1e-6),z['p'+j],atol=1e-12,rtol=0.)
        L=-np.log2(np.maximum(1e-15,np.where(truth[:,:,None],f,1-f)))
        wt=(a[:,None]*L).sum(2)
        return L.mean(2),wt-loss(p),wt,loss(p)-loss(z['p'+j])
    u4,j4,w4,k4=chain('4');u1,j1,w1,k1=chain('100')
    chainJ=b*j4+(1-b)*j1;clip=b*k4+(1-b)*k1
    timeJ=b*loss(z['p4'])+(1-b)*loss(z['p100'])-loss(mix)
    postJ=o*loss(z['post'])+(1-o)*loss(mix)-loss(z['p'])
    np.testing.assert_allclose(chainJ+timeJ+clip,b*w4+(1-b)*w1-loss(mix),atol=1e-11,rtol=0)
    assert timeJ.min()>-1e-9 and postJ.min()>-1e-9
    miss=lambda k:((z[k]>=.5)!=truth)
    m1=miss('p1');m4=miss('p4')
    c=z['sd25']<.001
    high=z['var']>=.75
    cols=[loss(z['post']),o,b,loss(mix),loss(z['p1']),loss(z['p4']),loss(z['p100']),u4,u1,loss(z['z100'].mean(2).clip(1e-6,1-1e-6)),j4,j1,chainJ,timeJ,postJ,clip,c,c&high,high,c&~high,~high,m1&~m4,~m1&m4]
    active=z.get('active',np.zeros((len(y),1),bool))&ok.any(1)[:,None]
    ratio=z.get('ratio',np.zeros_like(active))
    a=np.column_stack([data,*[rows(t) for t in cols],((ratio>1e-6)&active).sum(1),active.sum(1),rows(m4),rows(miss('p100')),rows(miss('mix'))])
    assert a.shape==(2048,len(FIELDS)) and np.isfinite(a).all()
    return a
def averages(rows):
    ans={}
    for a in ALL:
        for s in SEEDS:
            for swap in (['']+SWAPS if a=='Joint' else ['']):
                suffix='_'+swap if swap else ''
                k=a+('To'+swap if swap else '')
                ans[k,s]=np.mean([rows[n+suffix] for seed,_,n in names(a) if seed==s],axis=0)
            for swap in (['']+SWAPS if a=='Joint' else ['']):
                k=a+('To'+swap if swap else '')
                if s==SEEDS[-1]:ans[k,'avg']=np.mean([ans[k,u] for u in SEEDS],axis=0)
    return ans
def sampling():
    g=np.random.default_rng(1218911)
    return np.hstack([g.integers(t,t+1024,size=(5000,1024),dtype=np.int32) for t in (0,1024)])
def pairs(agg):
    ix=sampling();n=agg['Joint','avg'][:,0];den=n[ix].sum(1)
    out={}
    for s in SEEDS:
        for k,t in agg:
            if s!=t or k=='Joint':continue
            cols=['bits']
            if k in ['DynJoint','Dynamic','JointToFull','JointToReset','JointToDiag']:
                cols+=['mix','p100','U100','collapse25','Jchain','Jtime']
            for c in cols:
                j=FIELDS.index(c)
                diff=agg[k,s][:,j]-agg['Joint',s][:,j]
                bs=np.concatenate([diff[part].sum(1) for part in np.array_split(ix,20)])/den
                out[f'{s}/{k}/{c}']=[float(diff.sum()/n.sum()),*np.percentile(bs,[2.5,97.5]).tolist()]
    return out
def main():
    checks=get(OUT/'replay'/'checks.json')
    for a in ALL:assert verify(OUT/('test_'+a))==checks['parents'][a]
    assert verify(OUT/'lock')==checks['lock']
    sel=get(OUT/'lock'/'selection.json')
    for k,h in sel['sha'].items():assert sha(DIR/k)==h
    parent=verify(OUT/'queries')
    y=np.load(OUT/'queries'/'answers.npy')
    with np.load(OUT/'queries'/'input.npz') as q:np.testing.assert_allclose(q['m']*q['scale'],abs(y),atol=1e-10)
    rows={};timing={};streams={};codes={};pars={};zout={'truth':y[y!=0]>0,'ok':y!=0}
    for a in ALL:
        d=OUT/('test_'+a)
        for seed,init,k in names(a):
            t=get(d/(k+'.json'))
            timing[k]=sum(t['times'])*1000/len(y)
            pars[k]=np.exp(np.array(t['params']['hyper'][:2]).clip([-5,-4],[3,5])).tolist()
            with np.load(d/(k+'.npz')) as p:
                for b in (['']+SWAPS if a=='Joint' else ['']):
                    prefix=b+'_' if b else ''
                    z={n[len(prefix):]:p[n] for n in p.files if n.startswith(prefix) and '_' not in n[len(prefix):]}
                    rows[k+('_'+b if b else '')]=measure(z,y)
                if sel['win'][f'{a}_{seed}']==k:
                    prob=p['p'][y!=0];zout[k]=prob
                    buf,num=pack(prob,zout['truth'])
                    assert np.array_equal(unpack(prob,buf),zout['truth'])
                    streams[k]=buf;codes[k]=num
        print(a,'scored',flush=True)
    agg=averages(rows);stats={f'{k}/{s}':summary(t) for (k,s),t in agg.items()}
    comp=pairs(agg)
    d=OUT/'audit';d.mkdir(exist_ok=False)
    for k,v in streams.items():(d/(k+'.bin')).write_bytes(v)
    np.savez_compressed(d/'symbols.npz',**zout)
    np.savez_compressed(d/'rows.npz',**rows)
    write(d/'summary.json',dict(utc=now(),input=parent,replay=verify(OUT/'replay'),n=int((y!=0).sum()),empty=int((y==0).all(1).sum()),fields=FIELDS,results=stats,contrasts=comp,times=timing,hyper=pars,coding=codes))
    for path,header,values in [('metrics',['method']+FIELDS,[[k,*[v[n] for n in FIELDS]] for k,v in stats.items()]),
            ('initializations',['model']+FIELDS,[[k,*[summary(v)[n] for n in FIELDS]] for k,v in rows.items()]),
            ('intervals',['contrast','mean','lower','upper'],[[k,*v] for k,v in comp.items()]),
            ('selected',['model','val','test','code_bits','ms'],[[k,sel['records'][k]['loss'],summary(rows[k])['bits'],v,timing[k]] for k,v in codes.items()])]:
        with (d/(path+'.csv')).open('x',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(values)
    seal(d)
    print('PASS',verify(d))
if __name__=='__main__':main()
