// Same scalar parent, SIMD primitives, initialization and final scoring as uwb_frontier.
#include <array>
#include "kernel.cpp"
struct GatePars{ Pars m; double t[8][8]; };
static_assert(sizeof(GatePars)==137*sizeof(double));
template<int arm> static inline V gated(const Window &z,const GatePars &p,int K){
    V base[8];init(z,base);
    X first{};
    for(int j=0;j<8;j++){first.a[j]=base[j].x;first.b[j]=base[j].y;first.c[j]=base[j].z;}
    X w=first,d={},h[5]={};
    W mem[5]={},local[5]={};
    for(int k=0;k<K;k++){
        const Ctrl &c=p.m.c[k]; const double *t=p.t[k];
        X u[5],raw[5],center=w+d*fill(c.extra),q[5],rhs={},total={};
        W r[5],z0[5],post[5],dsq[5],den[5],ss=fill(.01);
        Chol mat(fill(.04));
        for(int i=0;i<5;i++){
            q[i]=center-vec(z.A[i]);
            X diff=q[i]-h[i]; W len=mag(diff);
            u[i]=normalized(diff,len);r[i]=z.y[i]-len;
            raw[i]=u[i]*r[i];z0[i]=r[i]-inner(u[i],h[i]);
            mat.add(u[i],fill(1.));rhs=rhs+u[i]*z0[i];
        }
        W a=mat.a,b=mat.b,cc=mat.c,d0=mat.d,e=mat.e,f=mat.f;
        W A=d0*f-e*e,B=cc*e-b*f,C=b*e-cc*d0,D=a*f-cc*cc,E=b*cc-a*e,F=a*d0-b*b;
        W inv=1./(a*A+b*B+cc*C);
        X delta=X{A*rhs.a+B*rhs.b+C*rhs.c,B*rhs.a+D*rhs.b+E*rhs.c,C*rhs.a+E*rhs.b+F*rhs.c}*inv;
        for(int i=0;i<5;i++){
            X v=q[i]+delta;W len=mag(v);post[i]=z.y[i]-len;
            if constexpr(arm!=3){
                ss+=.2*post[i]*post[i];
                X du=normalized(v,len)-u[i];dsq[i]=inner(du,du);
                den[i]=.5/_mm512_max_pd(len,fill(1.e-10));
            }
        }
        W R2=ss*(A+D+F)*inv,cap=2.*root(R2);
        for(int i=0;i<5;i++){
            W g=fill(1.);
            if constexpr(arm!=3){
                W risk=_mm512_min_pd(cap,root(dsq[i]*R2)+R2*den[i]);
                g=.04/(.04+risk*risk);
            }
            W value=arm==6?z0[i]-inner(u[i],delta):post[i];
            W write=.5*(arm==5?fill(1.):g)*value;
            W keep=(1.-.5*(arm==4?fill(1.):g))*mem[i];
            if constexpr(arm==1)keep=z0[i]-inner(u[i],delta)-post[i];
            if constexpr(arm==2){keep=mem[i];mem[i]=.8*mem[i]+.2*r[i];}
            if constexpr(arm!=1&&arm!=2)mem[i]=keep+write;
            local[i]=.5*(local[i]+r[i]);
            W sq=r[i]*r[i];
            W diff=((t[0]*r[i]+.2*t[1])*r[i]+(t[2]*r[i]+.2*t[3])*local[i]+(t[4]*r[i]+.2*t[5])*write+(t[6]*r[i]+.2*t[7])*keep)/(.04+sq);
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
    static auto fnarray=std::array{todo<0>,todo<1>,todo<2>,todo<3>,todo<4>,todo<5>,todo<6>};
    auto fn=fnarray[arm];
    auto t=chrono::steady_clock::now();
    fn(z,n,*p,prefix,out);
    return chrono::duration<double,micro>(chrono::steady_clock::now()-t).count()/n;
}
