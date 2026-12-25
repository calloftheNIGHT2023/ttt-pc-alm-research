from data_uwb import *
import csv,io
def export():
    lock()
    stages=['input','pre','train','contexts','pred','timing','scores','audit','account','bound']
    hashes={k:verify(R/k) for k in stages}
    hashes['export.py']=sha(H/'export.py')
    files={}
    for name in ['input/archive.json','pre/checks.json','pre/freeze.json','scores/geometry.json','scores/measures.json','timing/times.json','audit/audit.json','account/account.json','bound/bound.json']:
        files[Path(name).name]=(R/name).read_bytes()
    table=get(R/'scores'/'measures.json');timing=get(R/'timing'/'times.json')['us']
    history=get(R/'train'/'hist.json')
    rows=[];matched=[]
    for method in ARMS:
        for seed in SEEDS:
            key=f'{method}_{seed}'
            s=table[key]
            for j,z in enumerate(s['rows']):
                k=z['k']
                rows.append(dict(method=method,seed=seed,k=k,rmse_cm=z['rmse']*100,mse=z['mse'],mae_cm=z['mae']*100,
                        pos_cm=z['position']*100,wrong=z['wrong'],good_wrong=z['good_wrong'],good_mse=z['good_mse'],
                        delta=z['diff'][0],lo95=z['diff'][1],hi95=z['diff'][2],runtime_us=timing.get(f'{method}_{k}',''),
                        train_s=history.get(key,{}).get('sec',''),stored_params=history.get(key,{}).get('pars','')))
        pair=[table[f'{method}_{seed}'] for seed in SEEDS]
        def avg(j,k):return np.mean([b['rows'][j][k] for b in pair])
        fea=pair[0]['feasible']
        matched.append(dict(method=method,rmse1_cm=100*np.sqrt(avg(0,'mse')),rmse2_cm=100*np.sqrt(avg(1,'mse')),
                     rmse4_cm=100*np.sqrt(avg(2,'mse')),rmse8_cm=100*np.sqrt(avg(3,'mse')),mae4_cm=100*avg(2,'mae'),pos4_cm=100*avg(2,'position'),
                     mean_mse=avg(2,'mse'),wrong4=avg(2,'wrong'),good_wrong4=avg(2,'good_wrong'),
                     us4=timing.get(method+'_4',''),time_prefix=fea,within_time_rmse_cm=100*np.sqrt(avg(K.index(fea),'mse')) if fea else ''))
    for name,items in [('curves.csv',rows),('table.csv',matched)]:
        buf=io.StringIO(newline='')
        w=csv.DictWriter(buf,fieldnames=list(items[0].keys()),lineterminator='\n')
        w.writeheader();w.writerows(items);files[name]=buf.getvalue().encode()
    d=H/'evidence'
    if d.exists():
        verify(d)
        assert get(d/'chain.json')==hashes
        for k,v in files.items():assert (d/k).read_bytes()==v
    else:
        d.mkdir()
        for k,v in files.items():
            with (d/k).open('xb') as f:f.write(v)
        write(d/'chain.json',hashes)
        seal(d)
    print(verify(d))
if __name__=='__main__':export()
