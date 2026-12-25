"""Only aggregate statistics are exported. Raw data, coefficients and scores stay local."""
from ratings import *
import csv,io
def export():
    frozen()
    hs={d:verify(R/d) for d in ['input','pre','train','out','support','analysis','bench','review','span']}
    timing=get(R/'bench'/'times.json')
    stats=get(R/'analysis'/'scores.json')
    fit=get(R/'train'/'training.json')
    meta=get(R/'out'/'meta.json')
    def csvstring(rows):
        h=io.StringIO(newline='')
        w=csv.DictWriter(h,fieldnames=list(rows[0].keys()),lineterminator='\n')
        w.writeheader();w.writerows(rows)
        return h.getvalue().encode('utf-8')
    table=[];changes=[];states=[]
    for name in ARMS:
        for seed in S:
            key=f'{name}_{seed}'
            s=stats[key]
            for j,k in enumerate(K):
                d,lo,hi=s['diff'][j]
                us=timing['per_episode_us'].get(f'{name}:{k}','')
                table.append(dict(method=name,seed=seed,budget=k,mse=s['mse'][j],rmse=s['rmse'][j],mae=s['mae'][j],
                           mse_minus_pc=d,lo95=lo,hi95=hi,microseconds=us,train_s=fit.get(key,{}).get('sec',''),
                           stored_params=fit.get(key,{}).get('params',''),feasible_k=(s['feasible'] or {}).get('k',''),
                           feasible_mse=(s['feasible'] or {}).get('mse','')))
            changes.append(dict(method=name,seed=seed,pc_wins=s['wins'],twice_alignment=s['align'],cost=s['energy'],
                              net=s['diff'][2][0],orth_cost=s['perp_energy'],orth_net=s['perp_net'][0],orth_lo=s['perp_net'][1],orth_hi=s['perp_net'][2]))
            if name in CORE:
                for i,(p,m) in enumerate(zip(fit[key]['table'],meta[key]['stats'])):
                    states.append(dict(method=name,seed=seed,k=i+1,q_abs=m[0],saturated=m[1],raw_rms=m[2],lambda_avg=m[3],T=m[4],
                        gamma=.5/(1+np.exp(-p[4])) if name in ['PC','Local','Hybrid'] else 0.,momentum=.95*np.tanh(p[5]) if name in ['Dynamic','Hybrid'] else 0.))
    d=H/'evidence'
    outputs={'curves.csv':csvstring(table),'risk.csv':csvstring(changes),'state.csv':csvstring(states)}
    for fn in ['pre/checks.json','review/audit.json','span/span.json','pre/freeze.json','bench/times.json']:
        outputs[Path(fn).name]=(R/fn).read_bytes()
    if d.exists():
        verify(d)
        assert get(d/'chain.json')==hs
        for f,z in outputs.items():assert (d/f).read_bytes()==z
    else:
        d.mkdir()
        for f,z in outputs.items():
            with (d/f).open('xb') as fp:fp.write(z)
        write(d/'chain.json',hs)
        seal(d)
    print('aggregate evidence',verify(d))
if __name__=='__main__':export()
