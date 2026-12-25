from blocks import *
import psutil,subprocess
def launch(stage):
    todo=ARMS.copy()
    procs={};err=[]
    while todo or procs:
        for a,(p,f) in list(procs.items()):
            if p.poll() is None:continue
            f.close()
            del procs[a]
            print(a,p.returncode,flush=True)
            if p.returncode:err.append(a)
        if todo and len(procs)<3 and psutil.virtual_memory().available>1.65e9:
            a=todo.pop(0)
            f=(ROOT/(stage+'_'+a+'.log')).open('x')
            args=['fit_dct.py',a] if stage=='train' else ['eval_dct.py',stage,a]
            p=subprocess.Popen([sys.executable,'-B','-u',*args],cwd=HERE,stdout=f,stderr=subprocess.STDOUT)
            procs[a]=p,f
            print(a,p.pid,flush=True)
            time.sleep(1)
        elif not procs and todo:raise RuntimeError('low memory')
        else:time.sleep(1)
    if err:raise RuntimeError(err)
if __name__=='__main__':launch(sys.argv[1])
