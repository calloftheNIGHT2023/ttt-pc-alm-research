from base import *
from PIL import Image
import io,pyarrow as pa,torchvision as tv
from torchvision.models import resnet50,ResNet50_Weights
def run(split):
    part='features' if split=='train' else 'test_features'
    d=ROOT/part
    ck=CK
    data=DATA/('cifar10-'+split+'.arrow')
    if split=='test':
        verify(ROOT/'validation')
        verify(ROOT/'features')
    d.mkdir(parents=True,exist_ok=False)
    assert sha(ck)==HASH['weight'] and sha(data)==HASH[split]
    spec=ResNet50_Weights.IMAGENET1K_V1
    assert spec.url.endswith(ck.name)
    device=sys.argv[2]
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    write(d/'freeze.json',dict(utc=now(),device=device,code=source(),inputs=HASH,weights=spec.url,tv=tv.__version__,
        torch=str(torch.__version__),transform=str(spec.transforms()),lock=None if split=='train' else sha(ROOT/'validation'/'lock.json')))
    src=pa.ipc.open_stream(pa.memory_map(str(data))).read_all()
    size=50000 if split=='train' else 10000
    assert len(src)==size
    net=resnet50(weights=None)
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
    net=net.requires_grad_(False).eval()
    prep=spec.transforms()
    def image(i):return Image.open(io.BytesIO(src['img'][i].as_py()['bytes'])).convert('RGB')
    xx=torch.stack([prep(image(i)) for i in range(4)])
    expected=net(xx)
    net=net.to(device)
    feat=torch.nn.Sequential(*list(net.children())[:-1],torch.nn.Flatten())
    z=feat(xx.to(device))
    discrepancy=(net.fc(z).cpu()-expected).abs().max().item()
    assert discrepancy<.001,discrepancy
    print('checked',discrepancy,device,flush=True)
    start=time.perf_counter()
    vs=[]
    for j in range(0,size,64):
        rgb=torch.stack([prep(image(i)) for i in range(j,min(j+64,size))])
        v=feat(rgb.to(device)).cpu()
        if not j:assert torch.allclose(v[:4],z.cpu(),rtol=.0005,atol=1.e-4)
        vs.append(v)
        if j%6400==0:print(j,round(time.perf_counter()-start,2),flush=True)
    x=torch.cat(vs)
    assert x.shape==(size,2048) and torch.isfinite(x).all()
    torch.save(x,d/'resnet50.pt')
    elapsed=time.perf_counter()-start
    x=x.double()
    if split=='train':
        mean=x[:40000].mean(0)
        train=x[:40000]-mean
        l,V=torch.linalg.eigh(train.T@train/40000)
        l,V=l[-64:].flip(0),V[:,-64:].flip(1)
        scale=l.mean().sqrt()
        stats=dict(mean=mean,projection=V,scale=scale,std=l.sqrt()/scale,
                   energy=l.sum()/(train.square().sum()/40000))
        torch.save(stats,d/'basis.pt')
    else:
        stats=torch.load(ROOT/'features'/'basis.pt',map_location='cpu',weights_only=True)
    raw=(x-stats['mean'])@stats['projection']/stats['scale']
    white=raw/stats['std']
    labels=torch.tensor(src['label'].to_pylist(),dtype=torch.long)
    assert set(labels.tolist())==set(range(10))
    if split=='train':
        assert (white[:40000].T@white[:40000]/40000-torch.eye(64)).abs().max()<1.e-8
    torch.save(dict(raw=raw,white=white,scale=stats['std'],labels=labels),d/'projected.pt')
    report=dict(utc=now(),cpu_gpu_logits=discrepancy,seconds=elapsed,energy=stats['energy'].item(),
        ratio=(stats['std'][0]/stats['std'][-1]).square().item(),n=size,
        peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
    write(d/'check.json',report)
    print(report)
    seal(d)
if __name__=='__main__':
    with torch.no_grad():run(sys.argv[1])
