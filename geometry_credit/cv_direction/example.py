from fractions import Fraction as F
def witness():
    keys=[(1,1),(2,-2),(3,1)]
    q=[(-F(1,50),1),(F(9,100),-1)]
    def step(w,h,keep,p):
        a=[x*w[0]+z*w[1]-keep*u for (x,z),u in zip(keys,h)]
        corr=[(F(3,4) if s<1 else F(1,10))*(1-s) for s in a]
        hn=[F(4,5)*v for v in corr]
        t=[aa+r+u for aa,r,u in zip(a,corr,hn)]
        return [(2*sum(row[k]*v for row,v in zip(keys,t))+p*w[k])/(d+p) for k,d in enumerate((28,12))],hn
    def signs(w):return tuple(x*w[0]+z*w[1]>0 for x,z in q)
    results={}
    for keep in [0,1]:
        w,h=step([F(0),F(0)],[0]*3,keep,0)
        assert w==[F(81,140),0] and h==[F(3,5)]*3
        w,h=step(w,h,keep,0)
        assert w==([F(98019,196000),F(741,28000)] if keep else [F(115011,196000),F(2301,28000)])
        assert signs([1,F(1,20)])==(True,True) and signs([1,F(1,5)])==(True,False)
        results[str(keep)]=dict(two=[str(u) for u in w],ratio=float(w[1]/w[0]))
        ratios=[]
        for j in range(32):
            u=[(2*j/31-1)*1e-5,0.]
            h=[0.]*3
            for t in range(100):u,h=step(u,h,keep,0 if t<2 else 1e9)
            assert signs(u)==(True,bool(keep))
            ratios.append(float(u[1]/u[0]))
        results[str(keep)]['ratio100']=[min(ratios),max(ratios)]
    return results
if __name__=='__main__':print(witness())
