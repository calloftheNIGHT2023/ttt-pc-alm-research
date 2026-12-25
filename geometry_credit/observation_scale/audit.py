"""Portable score-only checks. In the full local directory --full also verifies sealed predictions."""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

DIR=Path(__file__).resolve().parent
E=DIR/'evidence'
def need(x,message):
    if not x:raise ValueError(message)
def load(name):
    return json.loads((E/name).read_bytes())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def close(a,b):
    need(np.allclose(a,b,rtol=1.e-9,atol=1.e-11),("mismatch",np.max(np.abs(np.array(a)-np.array(b)))))
def boot(d,idx):
    # Separate indexing per seed gives equal weight to each of the two streams.
    bs=(d[0][idx[0]].mean(-1)+d[1][idx[1]].mean(-1))/2
    return dict(mean=float(d.mean()),ci=np.quantile(bs,[.025,.975]).tolist(),streams=d.mean(axis=1).tolist())
def fold(a,v):
    s=np.sqrt(v)
    return 2*s*norm.pdf(a/s)+a*(2*ndtr(a/s)-1)
def full_replay(name,raw,idx):
    from study import inputs,projected
    feat,n,sd,law=name.split("_")
    n=int(n)
    bank=projected() if feat=="resnet" else None
    paths=[]
    for i,seed in enumerate((122301,122302)):
        x,teacher,noise,_=inputs(feat,seed,bank)
        f=E/"predictions"/f"{feat}_{seed}_{n}_{sd}_{law}.npz"
        with np.load(f) as q:
            pred=q['pred']
            source=pred[:,:,:,0,2]
            var=q['var'][:,None,:]
            y=np.abs(np.einsum('bqd,bd->bq',x[:,192:],teacher)+noise[:,192:]/2)
            m=np.abs(np.einsum('bqd,bd->bq',x[:,192:],teacher))
            mu=fold(m,.25)
            close(fold(source,var),pred[:,:,:,0,0])
            close(((y[:,:,None]-pred[:,:,:,0,0])**2).mean(axis=1),raw['observed_routed'][i])
            vals=np.empty((96,2,2))
            for s,u in enumerate((1,3)):
                for t,v in enumerate((1,3)):
                    vals[:,s,t]=np.square(fold(source[:,:,u],var[:,:,v])-mu).mean(axis=1)
            close(vals[:,0,0],raw['excess_routed'][i,:,1])
            close(vals[:,1,1],raw['excess_routed'][i,:,3])
            paths.append(vals)
    paths=np.array(paths)
    z=paths[:,:,0,0]-paths[:,:,1,1]
    state=(paths[:,:,0,:]-paths[:,:,1,:]).mean(axis=-1)
    read=(paths[:,:,:,0]-paths[:,:,:,1]).mean(axis=-1)
    close(z,state+read)
    return paths
def run(full=False,generate=False):
    seal=load('sealed.json')
    results=load('audit.json')
    need(results['seal']==sha(E/'sealed.json') and len(seal['files'])==32,"seal")
    for k,h in seal['kernels'].items():
        need(sha(DIR/k)==h,k)
    need(sha(E/'preflight.json')==seal['preflight'],"preflight")
    if full:
        for name,h in seal['files'].items():
            need(sha(E/'predictions'/(name+'.npz'))==h,name)
    out={}
    idx=np.random.default_rng(122391).integers(96,size=(2,5000,96))
    need(len(results['hashes'])==16,"all cells")
    for name,h in sorted(results['hashes'].items()):
        p=E/'metrics'/(name+'.npz')
        need(sha(p)==h,name)
        with np.load(p) as z:raw={k:z[k] for k in z.files}
        feat,n,s,law=name.split('_')
        v=(int(s)/10)**2
        m=results["results"][name]["metrics"]
        for k,arr in raw.items():
            close(arr.mean(axis=0) if k=="times" else np.concatenate(arr).mean(axis=0),m[k])
        close(abs(raw["var"]-v),raw["mae"])
        close(raw["terms"][:,:,:,0],raw["var"][:,:,2:])
        close(raw["truth"],v)
        def gap(field):return field[:,:,1]-field[:,:,3]
        def high(a):return a[:,:,3]
        def paired(key):
            z=boot(gap(raw[key]),idx)
            for k,vv in z.items():close(vv,results["results"][name]["contrasts"][key+"_df_minus_high"][k])
            return z
        result={k:paired(k) for k in ['mae','excess_routed','observed_routed','clean_routed']}
        for typ in ('excess','clean','observed'):
            arms=raw[typ]
            route=raw['route'][:,:,None]
            condition=np.where(route,arms[:,:,:,1,1],arms[:,:,:,0,0])
            plain=np.where(route,arms[:,:,:,1,2],arms[:,:,:,0,2])
            close(condition,raw[typ+'_routed'])
            result[typ+"_plain"]=dict(means=plain.mean(axis=(0,1)).tolist(),df_minus_high=boot(gap(plain),idx))
            result[typ+"_plus_readout"]=boot(gap(condition)-gap(plain),idx)
        result["var_sd"]=np.concatenate(raw["var"]).std(0,ddof=1).tolist()
        result["joint_pass"]=all(min(result[k]["streams"])>0 and result[k]["ci"][0]>0
                                 for k in ("excess_routed","mae"))
        if (n,s,law)==("192","5","inner"):
            path=E/'metrics'/(name+'_swap.npy')
            if full:
                vals=full_replay(name,raw,idx)
                if generate:
                    with path.open("xb") as f:np.save(f,vals)
                else:close(np.load(path),vals)
            vals=np.load(path)
            a=(vals[:,:,0,:]-vals[:,:,1,:]).mean(-1)
            b=(vals[:,:,:,0]-vals[:,:,:,1]).mean(-1)
            close(a+b,gap(raw["excess_routed"]))
            result["swaps"]=dict(means=vals.mean(axis=(0,1)).tolist(),state=boot(a,idx),
                                 readout=boot(b,idx),hash=sha(path))
        out[name]=result
    dest=E/'post.json'
    report=dict(cells=out,audit=sha(E/"audit.json"),protocol=sha(DIR/"POST_PLAN.md"),script=sha(Path(__file__)))
    if generate:
        need(full,"--generate requires --full")
        with dest.open("x") as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
    else:
        ref=load("post.json")
        def check_value(x,y):
            if isinstance(x,dict):
                need(x.keys()==y.keys(),"keys")
                for k in x:check_value(x[k],y[k])
            elif isinstance(x,(str,bool)):need(x==y,x)
            else:close(x,y)
        check_value(report,ref)
    for feat in ["gaussian","resnet"]:
        name=feat+"_192_5_inner"
        print(feat,out[name]["joint_pass"],out[name]["swaps"])
    print("PASS 16 paired cells, conditional scale terms and 2 x 2 readout checks", "full" if full else "portable")
if __name__=="__main__":
    run("--full" in sys.argv,"--generate" in sys.argv)
