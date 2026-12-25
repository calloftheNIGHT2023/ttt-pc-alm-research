from audit_vision import *
def run():
    d=ROOT/'tail'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(code={n:sha(HERE/n) for n in ['TAIL.md','tail.py']},source=verify(ROOT/'audit')))
    out={};rows=[]
    for geo in GEOS:
        p=ROOT/('pred_'+geo)
        verify(p)
        Y=np.load(p/'amp_answers.npy')
        den=Y.var(1,ddof=1).clip(1e-8)
        with np.load(p/'amp.npz') as z:
            for arm in ARMS:
                for seed in SEEDS:
                    key=f'{geo}_{arm}_{seed}'
                    e=((z[key+'chains']-Y[:,:,None])**2).mean(1)/den[:,None]
                    W=z[key+'pred']
                    loss=((Y-W)**2).mean(1)/den
                    count=(e<.01).sum(1)
                    data=dict(count=float(count.mean()),none=int((count==0).sum()),lost=int(((loss>=.01)&(count>0)).sum()),
                            failures=int((loss>=.01).sum()),largest=int(loss.argmax()),peak=float(loss.max()),
                            low_chain_at_peak=int(count[loss.argmax()]),min_at_peak=float(e[loss.argmax()].min()),
                            peak_share=float(loss.max()/loss.sum()))
                    if arm!='Ridge':
                        full,reset=(W,z[key+'swap']) if arm=='Full' else (z[key+'swap'],W)
                        D=full-reset
                        align=(2*(Y-reset)*D).mean(1)/den
                        cost=(D**2).mean(1)/den
                        np.testing.assert_allclose(align-cost,(((Y-reset)**2).mean(1)-((Y-full)**2).mean(1))/den,atol=1e-10)
                        data.update(align=float(align.mean()),cost=float(cost.mean()))
                    out[key]=data
                    rows.extend([key,i,n,l] for i,(n,l) in enumerate(zip(count,loss)))
    write(d/'summary.json',out)
    with (d/'counts.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','task','count','nmse'])
        w.writerows(rows)
    print(seal(d))
    for k,v in out.items():print(k,round(v['count'],2),v['none'],v['lost'],round(v.get('align',0),5),round(v.get('cost',0),5))
if __name__=='__main__':run()
