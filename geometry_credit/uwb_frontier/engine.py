from front import *
import subprocess,ctypes,functools
def build():
    assert np._core._multiarray_umath.__cpu_features__['AVX512F']
    d=R/'build';d.mkdir(exist_ok=True)
    c=(H.parent/'uwb_budget'/'native.cpp').read_text(encoding='utf8')
    changes={'extra,r;':'extra,r,pre;','temp[4]':'temp[8]','==61*':'==73*','1<<prefix':'prefix',
      'temp[prefix]':'temp[prefix-1]','(M==LM)?m.c[0].r:exp':'(k==0||c.v==0.)?c.pre:exp',
      'if(k+1<K)prev=log':'if(k+1<K && m.c[k+1].v!=0.)prev=log'}
    for a,b in changes.items():
        assert c.count(a)==1,a
        c=c.replace(a,b)
    (d/'parent.inc').write_text(c,encoding='utf8')
    gcc=Path('C:/msys64/mingw64/bin/g++.exe')
    env=os.environ.copy();env['PATH']=str(gcc.parent)+os.pathsep+env['PATH']
    flags=['-std=c++17','-shared','-static','-O3','-march=native','-fno-math-errno','-ffp-contract=off']
    dll=d/'simd.dll';assert not dll.exists()
    subprocess.run([str(gcc),*flags,'-I',str(d),str(H/'kernel.cpp'),'-o',str(dll)],env=env,check=True)
    write(d/'build.json',dict(gcc=subprocess.check_output([str(gcc),'--version'],env=env,text=True).splitlines()[0],flags=flags))
    seal(d)
@functools.lru_cache
def lib():
    dll=ctypes.CDLL(str(R/'build'/'simd.dll'))
    dll.execute.restype=ctypes.c_double
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    dll.execute.argtypes=[ctypes.c_int,ctypes.c_int,ptr,ctypes.c_int,ptr,ctypes.c_int,ptr]
    return dll
def par(m,n):
    old=native.params(m,TYPES[n])
    mat=old[:56].reshape(8,7)
    u=np.column_stack([mat,np.exp(mat[:,0].clip(-9,3))])
    return np.ascontiguousarray(np.r_[u.ravel(),[temp(m,k) for k in range(1,9)],old[-1]])
def call(z,p,n,k,mode,out):
    assert z.shape==(len(z),29) and p.shape==(73,) and out.shape==(len(z),3) and 1<=k<=8 and mode in [0,1]
    j=METHODS.index(TYPES[n])
    assert j<14
    return lib().execute(mode,j,z,len(z),p,k,out)
def simulate(z,p,n,k,mode):
    out=np.empty((len(z),3));call(z,p,n,k,mode,out)
    assert np.isfinite(out).all()
    return out
@torch.no_grad()
def match(m,n,a):
    p=par(m,n);z=native.packed(a)
    args=inputs(a)
    pred=forward(m,args).numpy()
    old=output(m,args).numpy()
    ref=pred[[0,1,3,7]] if n not in SINGLE else pred
    gap0=float(abs(ref-old).max())
    vals=[gap0]
    for mode in range(2):
        got=np.stack([simulate(z,p,n,k,mode) for k in steps(n)])
        vals.append(float(abs(got-pred).max()))
    assert max(vals)<1.e-8,(n,vals)
    return vals
