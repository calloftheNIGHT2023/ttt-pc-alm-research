from grid import *
import csv
def draws():
    g=np.random.default_rng(1219021)
    return np.hstack([g.integers(i,i+256,size=(5000,256),dtype=np.int32) for i in [0,256]])
def measure(p,y,ref):
    q=np.clip(p,1.e-12,1-1.e-12)
    return np.stack([((p-ref)**2).mean((2,3)),-(y*np.log2(q)+(1-y)*np.log2(1-q)).mean((2,3)),
        ((p-.5>=0)!=(y>0)).mean((2,3)),((p-y)**2).mean((2,3))],2)
def getcontrast(rows,task,seed,base,s,i,ix):
    k=f'{task}_PC_{seed}';n=f'{task}_{base}_{seed}' if base not in ['sensor','sumproduct','oracle'] else base
    diff=rows[n][s,:,i]-rows[k][s,:,i]
    return [float(diff.mean()),*np.quantile(diff[ix].mean(1),[.025,.975]).tolist()]
def main():
    ch=get(R/'reference'/'checks.json');assert verify(R/'pred')==ch['parent']
    sel=get(R/'lock'/'selection.json')
    for k,v in sel['sha'].items():assert sha(DIR/k)==v
    assert get(R/'queries'/'freeze.json')['utc']>sel['utc']
    parents={k:verify(R/k) for k in ['queries','pred','reference','lock']}
    y=np.load(R/'queries'/'answers.npy')
    ref=np.load(R/'reference'/'posterior.npy')
    params=get(R/'pred'/'params.json')
    rows={};times={};raw=R/'pred'
    for a in ARMS:
        for task,s,k in jobs(a):
            with np.load(raw/(k+'.npz')) as z:
                for name in z.files:
                    n=k if name=='native' else f'{task}_To{name}_{s}'
                    rows[n]=measure(z[name],y,ref)
                    if name=='native':times[n]=[float(np.median(params[k]['ms'][str(j)])) for j in K]
    with np.load(raw/'baselines.npz') as z:
        for name in z.files:
            p=z[name]
            if p.ndim==3:p=np.tile(p[None],(5,1,1,1))
            rows[name]=measure(p,y,ref)
    rows['oracle']=measure(np.tile(ref[None],(5,1,1,1)),y,ref)
    times['oracle']=[float(np.median(ch['ms']['exact']))]*5
    times['sumproduct']=[float(np.median(ch['ms'][str(k)])) for k in K]
    contrasts={};ix=draws()
    for task in TASKS:
        for seed in TR:
            for name in ['Dynamic','Reset','Closed','MultiClosed','ToReset','ToLocal','sensor','sumproduct','oracle']:
                for i in [0,2,4]:
                    contrasts[f'{task}/{seed}/{name}/{K[i]}']=getcontrast(rows,task,seed,name,i,int(task=='I'),ix)
    d=R/'audit';d.mkdir(exist_ok=False)
    np.savez_compressed(d/'rows.npz',**rows)
    summary={k:v.mean(1).tolist() for k,v in rows.items()}
    write(d/'summary.json',dict(utc=now(),parents=parents,ms=times,means=summary,contrasts=contrasts))
    with (d/'metrics.csv').open('x',newline='') as f:
        a=csv.writer(f)
        a.writerow(['method','steps','posterior_mse','bits','pixel_error','brier','ms'])
        for n,s in summary.items():
            for i,j in enumerate(K):a.writerow([n,j,*s[i],times[n][i] if n in times else ''])
    with (d/'pairs.csv').open('x',newline='') as f:
        a=csv.writer(f);a.writerow(['contrast','mean','lower','upper'])
        for n,v in contrasts.items():a.writerow([n,*v])
    seal(d);print('PASS',verify(d))
if __name__=='__main__':main()
