from queue_ret import here,root,os,sys,subprocess,psutil,time
arms=['Full','Reset','Observer','Direct','Linear','Weighted','ClosedRead','Kernel','Closed']
def run(mode):
    todo=list(arms)
    workers={};failed=[]
    while workers or todo:
        for k,(p,f) in list(workers.items()):
            if p.poll() is None:continue
            f.close()
            if p.returncode:failed.append(k)
            print(k,p.returncode,flush=True)
            del workers[k]
        if todo and len(workers)<6 and psutil.virtual_memory().available>2.5e9:
            k=todo.pop(0)
            f=(root/(mode+'_'+k+'.log')).open('x')
            p=subprocess.Popen([sys.executable,'-B','-u',str(here/'eval_ret.py'),mode,k],stdout=f,stderr=subprocess.STDOUT)
            workers[k]=(p,f)
            time.sleep(.7)
        elif not workers and todo:raise RuntimeError('RAM')
        else:time.sleep(1)
    if failed:raise RuntimeError(failed)
if __name__=='__main__':run(sys.argv[1])
