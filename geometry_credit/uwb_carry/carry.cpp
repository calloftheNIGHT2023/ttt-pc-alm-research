// Same scalar parent, SIMD primitives, initialization and final scoring as uwb_frontier.
#include <array>
#include "kernel.cpp"
struct GatePars{ Pars m; double t[8][4]; };
static_assert(sizeof(GatePars)==105*sizeof(double));
template<int arm> static inline V gated(const Window &z,const GatePars &p,int K){
    V base[8];init(z,base);
    X first{};
    for(int j=0;j<8;j++){first.a[j]=base[j].x;first.b[j]=base[j].y;first.c[j]=base[j].z;}
    X w=first,d={},h[5]={};
    W mem[5]={};X initial[5];
    for(int k=0;k<K;k++){
        const Ctrl &c=p.m.c[k]; const double *v=p.t[k];
        X u[5],raw[5],center=w+d*fill(c.extra);
        W r[5],innov[5],sum{};
        Chol mat(fill(.0001)); X rhs{};
        for(int i=0;i<5;i++){
            X diff=center-h[i]-vec(z.A[i]); W len=mag(diff);
            u[i]=normalized(diff,len);r[i]=z.y[i]-len;
            raw[i]=u[i]*r[i];
            if constexpr(arm==2)mem[i]=.5*(mem[i]+r[i]);
            else{
                W z0=r[i]-inner(u[i],h[i]);
                innov[i]=(arm==1)?z0:z0-mem[i];
                if constexpr(arm==4)sum+=innov[i];
                else{
                    if constexpr(arm==3){if(k==0)initial[i]=u[i];}
                    X a=arm==3?initial[i]:u[i];
                    mat.add(a,fill(1.));rhs=rhs+a*innov[i];
                }
            }
        }
        X corr{},total{};
        if constexpr(arm!=2 && arm!=4)corr=mat.solve(rhs);
        for(int i=0;i<5;i++){
            if constexpr(arm!=2){
                W fit;
                if constexpr(arm==4)fit=.2*sum;
                else fit=inner(arm==3?initial[i]:u[i],corr);
                mem[i]=(arm==1?W{}:mem[i])+(innov[i]-fit);
            }
            W sq=r[i]*r[i];
            W diff=(v[0]*sq+(.2*v[1])*r[i]+v[2]*r[i]*mem[i]+(.2*v[3])*mem[i])/(.04+sq);
            W gate=_mm512_min_pd(fill(2.),_mm512_max_pd(W{},1.+diff));
            total=total+raw[i]*gate;
        }
        X avg=total*fill(.2);
        X next=(w+avg*fill(c.beta)+first*fill(c.pre))*fill(1./(1.+c.pre));
        d=next-w;
        if(k+1<K)for(int i=0;i<5;i++)
            h[i]=raw[i]*fill(c.beta*c.alpha2)-d*fill(c.alpha);
        w=next;
    }
    W energy{};
    for(int i=0;i<5;i++){W r=mag(w-vec(z.A[i]))-z.y[i];energy+=r*r;}
    double best=_mm512_reduce_min_pd(energy);
    W wt;
    for(int j=0;j<8;j++)wt[j]=exp((best-energy[j])/(5*p.m.temp[K-1]));
    return V{sum8(wt*mag(w-vec(z.Q[0]))),sum8(wt*mag(w-vec(z.Q[1]))),sum8(wt*mag(w-vec(z.Q[2])))}/sum8(wt);
}
template<int arm> void todo(const Window* z,int n,const GatePars&p,int prefix,V*out){
    for(int i=0;i<n;i++)out[i]=gated<arm>(z[i],p,prefix);
}
extern "C" __declspec(dllexport) double choose_gate(int arm,const Window*z,int n,const GatePars*p,int prefix,V*out){
    static auto fnarray=std::array{todo<0>,todo<1>,todo<2>,todo<3>,todo<4>};
    auto fn=fnarray[arm];
    auto t=chrono::steady_clock::now();
    fn(z,n,*p,prefix,out);
    return chrono::duration<double,micro>(chrono::steady_clock::now()-t).count()/n;
}
