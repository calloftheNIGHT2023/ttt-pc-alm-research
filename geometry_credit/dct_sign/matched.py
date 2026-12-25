"""Endpoint checks at two common initializations. No optimizer or selection."""
from blocks import *
from audit_dct import replay,average,totals,diffs,sampling
def predict():
    from solver_dct import torch,restore,spec
    d=ROOT/'matched'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['matched.py','MATCHED.md','solver_dct.py','blocks.py','audit_dct.py']},
        parents={k:verify(ROOT/k) for k in ['queries','audit','lock']+ARMS}))
    x=dict(np.load(ROOT/'queries'/'input.npz'))
    models=get(ROOT/'lock'/'selection.json')['models']
    batches=[spec(x,slice(i,i+64)) for i in range(0,2048,64)]
    info={};pred={}
    with torch.no_grad():
        for arm in ARMS:
            hist=[json.loads(line) for line in (ROOT/arm/'steps.jsonl').read_bytes().splitlines()]
            for init in inits(arm):
                for seed in SEEDS:
                    k=f'{arm}_{seed}_{init}'
                    ck=ROOT/arm/f'{seed}_{init}_096.pt'
                    assert ck.name in models[f'{arm}_{seed}']['scores']
                    model=restore(ck)
                    params={n:p.numpy().tolist() for n,p in model.named_parameters()}
                    checks=[]
                    for i in [0,1024]:
                        u=replay(x,i,arm,params)[0]
                        checks.append(float(abs(model(spec(x,slice(i,i+1)),arm)[0].numpy()-u).max()))
                    assert max(checks)<1e-7
                    sub=[r for r in hist if r['seed']==seed and r['init']==init]
                    assert len(sub)==96
                    info[k]=dict(check=checks,seconds=sum(r['time'] for r in sub),sha=sha(ck))
                    pred[k]=torch.cat([model(b,arm) for b in batches]).numpy()
                    assert np.isfinite(pred[k]).all()
            print(arm,flush=True)
    write(d/'checks.json',info)
    np.savez_compressed(d/'pred.npz',**pred)
    seal(d)
def score():
    d=ROOT/'matched'
    parent=verify(d)
    for k,h in get(d/'freeze.json')['parents'].items():assert verify(ROOT/k)==h
    y=np.load(ROOT/'queries'/'answers.npy')
    rows={};comp={}
    ix=sampling()
    den=(y!=0).sum(1)[ix].sum(1)
    with np.load(d/'pred.npz') as z:
        for key in z.files:rows[key]=totals(z[key],y)[0]
    for seed in SEEDS:
        for init in inits('Full'):
            a=f'Full_{seed}_{init}'
            for arm in ARMS[1:]:
                b=f'{arm}_{seed}_'+(init if init in inits(arm) else 'flat')
                comp[a+' vs '+b]=diffs(rows,a,b,ix,den)
    dest=ROOT/'matched_audit'
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/'tasks.npz',**rows)
    write(dest/'summary.json',dict(utc=now(),src=parent,means={k:average(v) for k,v in rows.items()},comparisons=comp))
    seal(dest)
    print('PASS',verify(dest))
if __name__=='__main__':{'predict':predict,'score':score}[sys.argv[1]]()
