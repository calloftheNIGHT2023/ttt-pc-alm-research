"""Only this stage opens held-out signs after test predictions have been sealed."""
from common import *
from audit_dct import totals,average,pack,unpack
FIELDS=['n','bits','err','mse','U','p4','p100','eq','beta','select','J','changed','fixed','broken','early_err','first_err','brier','p1']
for j in STEPS:FIELDS+=['collapse'+str(j),'spread'+str(j),'q'+str(j)]
def measure(z,suffix,y):
    def value(k):return z[suffix+k]
    p=value('p')
    t,wrong=totals(p,y)
    ok=y!=0;label=y>0
    def count(x):return (ok*x).sum(1)
    def loss(p):return -np.log2(np.maximum(p,1e-15))
    def L(v):return count(loss(np.where(label,v,1-v)))
    chain=value('chain')
    weights=value('weight')[:,None,:]
    np.testing.assert_allclose(weights.sum(2),1.,atol=1e-12,rtol=0)
    assert np.isfinite(chain).all()
    end=value('p100')
    begin=value('p4')
    beta=value('gate')
    np.testing.assert_allclose((chain*weights).sum(2).clip(1e-6,1-1e-6),end,atol=1e-12,rtol=0)
    np.testing.assert_allclose(p,(end+beta*(begin-end)).clip(1e-6,1-1e-6),atol=1e-12,rtol=0)
    raw=loss(np.where(label[:,:,None],chain,1-chain))
    U=count(raw.mean(2))
    weighted=count((weights*raw).sum(2))
    a=(value('p1')>=.5)!=label;b=(begin>=.5)!=label
    assert np.all(count(a)-count(b)==count(a&~b)-count(b&~a))
    vals=[U,L(begin),L(end),L(chain.mean(2).clip(1e-6,1-1e-6)),count(beta),U-weighted,weighted-L(end),
          count(a!=b),count(a&~b),count(~a&b),count(b),count(a),count((p-label)**2),L(value('p1'))]
    for j in STEPS:
        sd=value('sd'+str(j))
        vals.extend([count(sd<.001),count(sd),count(value('q'+str(j)))])
    out=np.column_stack([t,*vals])
    assert out.shape==(2048,len(FIELDS)) and np.isfinite(out).all()
    return out
def summarize(a):
    d=a.sum(0)
    return dict(zip(FIELDS,[float(d[0])]+[float(v/(len(a) if i==3 else d[0])) for i,v in enumerate(d[1:],1)]))
def draws():
    g=np.random.default_rng(1218811)
    return np.hstack([g.integers(i,i+1024,size=(5000,1024),dtype=np.int32) for i in [0,1024]])
def pairs(rows):
    ix=draws()
    n=next(iter(rows.values()))[:,0]
    den=n[ix].sum(1)
    dif={}
    def cmp(name,a,b):
        diff=b-a
        values=np.concatenate([diff[s].sum(1) for s in np.array_split(ix,20)])/den
        dif[name]=[float(diff.sum()/n.sum()),*np.percentile(values,[2.5,97.5]).tolist()]
    pool={}
    for seed in SEEDS:
        for arm in ALL:
            for fork in ['']+forks(arm):
                k=arm+('To'+fork if fork else '')
                suffix='_'+fork if fork else ''
                pool[k]=np.mean([rows[f'{arm}_{seed}_{init}'+suffix] for init in modes(arm)],axis=0)
        a=pool['Shared']
        for k in [x for x in ALL if x!='Shared']+['SharedToFull','SharedToReset']:
            cmp(f'{seed}/vs/{k}',a[:,1],pool[k][:,1])
        cmp(f'{seed}/gate',a[:,1],a[:,6])
        cmp(f'{seed}/gateFull',pool['Full'][:,1],pool['Full'][:,6])
        cmp(f'{seed}/credit',pool['Full'][:,1],pool['FullToReset'][:,1])
        cmp(f'{seed}/share',pool['FullToShared'][:,1],pool['Full'][:,1])
        for k in ['Dynamic','Reset','Full','SharedToReset']:
            cmp(f'{seed}/single/{k}',a[:,4],pool[k][:,4])
        i=FIELDS.index('collapse25')
        cmp(f'{seed}/concentrate',pool['FullToReset'][:,i],pool['Full'][:,i])
        cmp(f'{seed}/reduce',pool['FullToShared'][:,i],pool['Full'][:,i])
    return dif
def main():
    parents=get(OUT/'replay'/'checks.json')['parents']
    lock=get(OUT/'selection'/'lock.json')
    assert verify(OUT/'selection')==get(OUT/'queries'/'freeze.json')['parent']
    assert lock['utc']<get(OUT/'queries'/'freeze.json')['utc']
    for k,h in lock['sha'].items():assert sha(DIR/k)==h
    for k,v in parents.items():assert verify(OUT/('test_'+k))==v
    assert verify_code()==lock['pre']
    with np.load(OUT/'selection'/'val.npz') as val,np.load(PRE/'data'/'1218711.npz') as vx:
        vy=vx['Y']
        for arm in ALL:
            for seed,init,key in names(arm):
                x=average(totals(val[key],vy)[0])[0]
                assert abs(lock['records'][key]['loss']-x)<1e-10
                assert lock['records'][lock['win'][f'{arm}_{seed}']]['loss']<=x+1e-10
    src={k:verify(OUT/k) for k in ['queries','selection','replay']}
    y=np.load(OUT/'queries'/'answers.npy')
    with np.load(OUT/'queries'/'input.npz') as q:np.testing.assert_allclose(abs(y),q['m']*q['scale'],atol=1e-10)
    rows={};codes={};times={};buffers={};press={}
    for arm in ALL:
        tr=OUT/('test_'+arm)
        for seed,init,key in names(arm):
            times[key]=sum(get(tr/(key+'.json'))['times'])*1e3/2048
            with np.load(tr/(key+'.npz')) as z:
                for f in ['']+forks(arm):
                    suffix=f+'_' if f else ''
                    name=key+('_'+f if f else '')
                    rows[name]=measure(z,suffix,y)
                    if suffix+'compression' in z:
                        x=z[suffix+'compression'].sum(0)
                        press[name]=float(x[0]/x[1])
                if key==lock['win'][f'{arm}_{seed}']:
                    prob=z['p'][y!=0];t=y[y!=0]>0
                    code,count=pack(prob,t)
                    assert np.array_equal(unpack(prob,code),t)
                    buffers[key]=code;codes[key]=count
        print('checked',arm,flush=True)
    stats={k:summarize(v) for k,v in rows.items()}
    comp=pairs(rows)
    dest=OUT/'audit'
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/'rows.npz',**rows)
    for k,code in buffers.items():(dest/(k+'.bin')).write_bytes(code)
    write(dest/'summary.json',dict(utc=now(),parents=src,fields=FIELDS,n=int((y!=0).sum()),empty=int((y==0).all(1).sum()),
        means=stats,comparisons=comp,coding=codes,ms=times,compression=press))
    seal(dest);print('PASS',verify(dest))
if __name__=='__main__':main()
