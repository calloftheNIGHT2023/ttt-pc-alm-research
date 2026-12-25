from common import *
import subprocess,psutil
def dispatch(stage):
    procs={};todo=list(TRAIN if stage=='fit' else ALL)
    while todo or procs:
        for k,(p,f) in list(procs.items()):
            if p.poll() is None:continue
            f.close();del procs[k]
            print(stage,k,p.returncode,flush=True)
            assert p.returncode==0
        if todo and len(procs)<3 and psutil.virtual_memory().available>2.0e9:
            a=todo.pop(0)
            f=(OUT/(stage+'_'+a+'.log')).open('x')
            args=['fit.py',a] if stage=='fit' else ['infer.py',stage,a]
            procs[a]=(subprocess.Popen([sys.executable,'-B','-u',*args],cwd=DIR,stdout=f,stderr=subprocess.STDOUT),f)
        elif not procs and todo:raise RuntimeError('insufficient RAM')
        else:time.sleep(.5)
if __name__=='__main__':dispatch(sys.argv[1])
