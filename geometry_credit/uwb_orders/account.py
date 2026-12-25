from core_order import *
from audit_rows import resample
def run():
    assert verify(H/'evidence')=='0a409bb84d1ea37d6acff7b0ebb64a43e87f1eb0066a4c3d83379d468cd2e90d'
    guard()
    for k,h in get(H/'evidence/chain.json')['stages'].items():assert verify(R/k)==h
    p=dict(np.load(R/'pred/raw.npz'));a=dict(np.load(R/'inputs/data.npz'));y=np.load(R/'score/truth.npy')
    err=dict(np.load(R/'score/errors.npz'))
    choices=get(R/'times/lock.json')['choices']
    out={}
    for s in SEEDS:
        names={n:key(s,n,8) for n in ['SC','CV','VC','SV','SF']}
        names.update({r['family']:r['median'] for r in choices if r['budget']==1. and r['seed']==s and r['family'] in ['C','Free']})
        v={k:err[n] for k,n in names.items()}
        g=.5*((v['VC']-v['SC'])+(v['SV']-v['CV']))
        w=.5*((v['CV']-v['SC'])+(v['SV']-v['VC']))
        f=v['SF']-v['SV'];pol=(v['Free']-v['SF'])-(v['C']-v['SC'])
        total=v['Free']-v['C']
        energy=0.;align=0.
        for left,right in [('SC','VC'),('CV','SV')]:
            z=p[names[left]];d=p[names[right]]-z
            energy=energy+.5*(d*d).mean(1)
            align=align+((z-y)*d).mean(1)
        assert max(np.max(abs(total-g-w-f-pol)),np.max(abs(g-energy-align)))<1e-12
        out[str(s)]={k:resample(a,t) for k,t in dict(structure=g,weights=w,release=f,policy=pol,total=total,energy=energy,align=align).items()}
    obj=dict(source=sha(Path(__file__)),plan=sha(H/'ACCOUNT.md'),results=out)
    file=H/'account.json'
    if not file.exists():write(file,obj)
    assert get(file)==obj
    for k,v in out.items():print(k,{t:[round(1000*a,4) for a in vals] for t,vals in v.items()})
if __name__=='__main__':run()
