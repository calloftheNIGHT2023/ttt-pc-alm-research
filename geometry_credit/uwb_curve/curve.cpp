// Same scalar parent, SIMD primitives, initialization and final scoring as uwb_frontier.
#include <array>
#include "kernel.cpp"
struct GatePars{ Pars m; double t[8][6]; };
static_assert(sizeof(GatePars)==121*sizeof(double));
template<int arm> static inline V gated(const Window &z,const GatePars &p,int K){
    V base[8];init(z,base);
    X first{};
    for(int j=0;j<8;j++){first.a[j]=base[j].x;first.b[j]=base[j].y;first.c[j]=base[j].z;}
    X w=first,d={},h[5]={};
    W mem[5]={};
    for(int k=0;k<K;k++){
        const Ctrl &c=p.m.c[k]; const double *t=p.t[k];
        X u[5],raw[5],center=w+d*fill(c.extra),q[5],rhs={},rhs2={},rhsh={};
        W r[5],z0[5],b[5],len[5];
        Chol mat(fill(.0001));
        for(int i=0;i<5;i++){
            q[i]=center-vec(z.A[i]);
            X diff=q[i]-h[i]; len[i]=mag(diff);
            u[i]=normalized(diff,len[i]);r[i]=z.y[i]-len[i];
            raw[i]=u[i]*r[i];z0[i]=r[i]-inner(u[i],h[i]);
            mat.add(u[i],fill(1.));rhs=rhs+u[i]*z0[i];
            if constexpr(arm==0||arm==4)rhsh=rhsh+u[i]*mem[i];
        }
        Chol pilot=mat;
        X delta=pilot.solve(rhs);
        for(int i=0;i<5;i++){
            if constexpr(arm!=4){
                b[i]=mag(q[i]+delta)-len[i]-inner(u[i],delta+h[i]);
                rhs2=rhs2+u[i]*b[i];
            }else b[i]=W{};
        }
        X curve={},past={},total={};
        if constexpr(arm!=4){Chol calc=mat;curve=calc.solve(rhs2);}
        if constexpr(arm==0||arm==4){if(k)past=mat.solve(rhsh);}
        for(int i=0;i<5;i++){
            W l{};
            if constexpr(arm==0||arm==4)l=inner(u[i],past);
            if constexpr(arm==2)l=mem[i];
            if constexpr(arm==3)l=inner(u[i],delta);
            W hb=inner(u[i],curve);
            W p0=z0[i]-b[i]-inner(u[i],delta)+hb;
            if constexpr(arm==0||arm==4)mem[i]=p0+l;
            if constexpr(arm==2)mem[i]=.5*(mem[i]+r[i]);
            W sq=r[i]*r[i],inv=1./(.04+sq);
            W diff=(t[0]*sq+(.2*t[1])*r[i]+t[2]*r[i]*p0+(.2*t[3])*p0)*inv;
            W gate=_mm512_min_pd(fill(2.),_mm512_max_pd(W{},1.+diff));
            W step=gate*r[i]+(t[4]+(.2*t[5])*r[i]*inv)*(hb+l);
            total=total+u[i]*step;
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
