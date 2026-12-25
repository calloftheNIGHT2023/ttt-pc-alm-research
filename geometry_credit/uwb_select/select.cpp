// Same scalar parent, SIMD primitives, initialization and final scoring as uwb_frontier.
#include <array>
#include "kernel.cpp"
struct GatePars{ Pars m; double t[8][3]; };
static_assert(sizeof(GatePars)==97*sizeof(double));
template<int arm> static inline V gated(const Window &z,const GatePars &p,int K){
    V base[8];init(z,base);
    X first{};
    for(int j=0;j<8;j++){first.a[j]=base[j].x;first.b[j]=base[j].y;first.c[j]=base[j].z;}
    X w=first,d={},h[5]={};
    for(int k=0;k<K;k++){
        const Ctrl &c=p.m.c[k];const double *v=p.t[k];
        X total={},raw[5];W residual[5];
        X center=w;
        if constexpr(arm!=1)center=center+d*fill(c.extra);
        for(int i=0;i<5;i++){
            X z0=center-h[i]-vec(z.A[i]);W l=mag(z0);
            residual[i]=z.y[i]-l;
            raw[i]=normalized(z0,l)*residual[i];total=total+raw[i];
        }
        X avg=total*fill(.2);
        W coef[5];
        if(k+1<K||arm==4){
            X adjust{};
            for(int i=0;i<5;i++){
                W r=residual[i],r2=r*r;
                W value{};
                if constexpr(arm!=2)value=.25*v[0]*(inner(raw[i],total)-r2);
                if constexpr(arm!=3)value+=v[1]*r2+(.2*v[2])*r;
                W diff=value/(.04+r2);
                if constexpr(arm==4){
                    W wt=_mm512_min_pd(fill(2.),_mm512_max_pd(W{},1.+diff));
                    adjust=adjust+raw[i]*wt;
                }else{
                    W wt=(arm==1?c.alpha:c.alpha2)+diff;
                    coef[i]=_mm512_min_pd(fill(1.),_mm512_max_pd(W{},wt));
                }
            }
            if constexpr(arm==4)avg=adjust*fill(.2);
        }
        X next=(w+avg*fill(c.beta)+first*fill(c.pre))*fill(1./(1.+c.pre));
        d=next-w;
        if(k+1<K){
            X neg=d*fill(c.alpha);
            for(int i=0;i<5;i++){
                if constexpr(arm==4)h[i]=raw[i]*fill(c.beta*c.alpha2)-neg;
                else h[i]=raw[i]*(c.beta*coef[i])-neg;
            }
        }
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
