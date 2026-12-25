from queue_ret import os,sys,subprocess,psutil,time,here,Path
root=Path(os.environ['JOINT_ROOT'])
def run(mode):
    todo=['Full','Observer','Reset','Last','Direct','Weighted','Plain','Closed']
    workers={};failed=[]
    while todo or workers:
        for k,(p,f) in list(workers.items()):
            if p.poll() is None:continue
            f.close()
            if p.returncode:failed.append(k)
            print(mode,k,p.returncode,flush=True)
            del workers[k]
        if todo and len(workers)<6 and psutil.virtual_memory().available>2.5e9:
            k=todo.pop(0)
            f=(root/(mode+'_'+k+'.log')).open('x')
            p=subprocess.Popen([sys.executable,'-B','-u',str(here/'joint.py'),mode,k],stdout=f,stderr=subprocess.STDOUT)
            workers[k]=(p,f)
            time.sleep(.7)
        elif not workers and todo:raise RuntimeError('RAM')
        else:time.sleep(1)
    if failed:raise RuntimeError(failed)
if __name__=='__main__':
    root.mkdir(exist_ok=False)
    run('train')
    subprocess.run([sys.executable,'-B',str(here/'joint.py'),'lock'],check=True)
    run('test')

