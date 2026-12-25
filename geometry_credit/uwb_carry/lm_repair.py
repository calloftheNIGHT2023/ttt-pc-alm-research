"""Fix just the scalar legacy LM history guard, preserving trained states and SIMD."""
import bench
from carry import *
from functools import lru_cache
fix=R/'scalar'
if not fix.exists():
    guard()
    assert not (R/'plan').exists()
    fix.mkdir()
    src=(e.R/'build/parent.inc').read_text()
    assert src.count('if constexpr(M!=LM)if(k+1<K')==1
    (fix/'parent.inc').write_text(src.replace('if constexpr(M!=LM)if(k+1<K','if(k+1<K'))
    gcc=Path('C:/msys64/mingw64/bin/g++.exe')
    env=os.environ.copy();env['PATH']=str(gcc.parent)+os.pathsep+env['PATH']
    flags=get(e.R/'build/build.json')['flags']
    subprocess.run([str(gcc),*flags,'-I',str(fix),str(o.F/'kernel.cpp'),'-o',str(fix/'scalar.dll')],env=env,check=True)
    write(fix/'repair.json',dict(error="LM torch vs scalar vs SIMD gaps [0.0,0.1944559630622753,3.552713678800501e-15]. Old constant LM skipped logging.",train=verify(R/'train'),code=sha(Path(__file__)),flags=flags,utc=now()))
    seal(fix)
verify(fix)
assert get(fix/'repair.json')['code']==sha(Path(__file__))
@lru_cache
def library():
    d=ctypes.CDLL(str(fix/'scalar.dll'))
    d.execute.argtypes=oldlib.execute.argtypes;d.execute.restype=ctypes.c_double
    return d
oldlib=e.lib()
original=e.call
def patched(z,p,n,k,mode,out):
    if n=='LM' and mode==0:
        return library().execute(0,e.METHODS.index('LM'),z,len(z),p,k,out)
    return original(z,p,n,k,mode,out)
e.call=patched
if __name__=='__main__':bench.run()
