// Parent file adapted mechanically by engine.py for 1..8 integer prefixes.
#include "parent.inc"
#include <immintrin.h>
using W=double __attribute__((vector_size(64)));
static inline W fill(double s){return W{}+s;}
static inline double sum8(W v){return _mm512_reduce_add_pd(v);}
static inline W root(W v){return _mm512_sqrt_pd(v);}
struct X{
 W a,b,c;
 X operator+(X y)const{return {a+y.a,b+y.b,c+y.c};}
 X operator-(X y)const{return {a-y.a,b-y.b,c-y.c};}
 X operator*(W y)const{return {a*y,b*y,c*y};}
};
static inline W inner(X x,X y){return x.a*y.a+x.b*y.b+x.c*y.c;}
static inline W mag(X x){return root(inner(x,x));}
static inline X vec(V p){return {fill(p.x),fill(p.y),fill(p.z)};}
static inline X normalized(X z,W dist){
 auto ok=dist>1e-10;W inv=1./(ok?dist:fill(1.));
 return {ok?z.a*inv:fill(1.),ok?z.b*inv:W{},ok?z.c*inv:W{}};
}
struct Chol{
 W a,b,c,d,e,f;
 Chol(W l):a(l),b{},c{},d(l),e{},f(l){}
 void add(X j,W wt){
    X v=j*wt;
    a+=v.a*j.a;b+=v.a*j.b;c+=v.a*j.c;d+=v.b*j.b;e+=v.b*j.c;f+=v.c*j.c;
 }
 X solve(X q){
    a=1./root(a); b*=a;c*=a;d=1./root(d-b*b);e=(e-b*c)*d;f=1./root(f-c*c-e*e);
    W x=q.a*a,y=(q.b-b*x)*d,z=(q.c-c*x-e*y)*f;
    z*=f;y=(y-e*z)*d;x=(x-b*y-c*z)*a;
    return {x,y,z};
 }
};
static inline W dyn(const Ctrl& c,W prev){
    if(c.v==0.)return fill(c.pre);
    W out;
    for(int j=0;j<8;j++)out[j]=exp(clamp(c.b+c.v*log(.01+prev[j]/5.),-9.,3.));
    return out;
}
template<int M> static V predict8(const Window &z,const Pars& m,int prefix){
    if constexpr(M==Closed||M==Multi)return predict<M>(z,m,prefix);
    V P[8];init(z,P);
    X p{};
    for(int j=0;j<8;j++){p.a[j]=P[j].x;p.b[j]=P[j].y;p.c[j]=P[j].z;}
    X w=p,d={},h[5]={};W last{},sum{};
    for(int k=0;k<prefix;k++){
        auto &c=m.c[k];W l=k?dyn(c,sum):fill(c.pre);
        Chol mat(l);sum=W{};X g={},res[5];W den{};
        W gain=k?fill(m.c[k-1].alpha):W{};
        W proj=k?fill(M==Flex?m.c[k-1].alpha2:m.c[k-1].alpha):W{};
        for(int i=0;i<5;i++){
            X center=w;
            if constexpr(M==PC||M==Free)center=center-h[i];
            if constexpr(M==Global||M==Weighted)center=center-h[0];
            if constexpr(M==Global||M==Weighted||M==Free)center=center+d*fill(c.extra);
            X v=center-vec(z.A[i]); W length=mag(v);X u=normalized(v,length);
            W r=z.y[i]-length;
            if(k+1<prefix && m.c[k+1].v!=0.)sum+=r*r;
            if constexpr(M==LM||M==GN||M==Robust){
                W wt=fill(1.);
                if constexpr(M==Robust)wt=1./(1.+r*r/(c.r*c.r));
                mat.add(u,wt);g=g+u*(r*wt);
            }else if constexpr(M==Weighted){
                W wt;for(int j=0;j<8;j++)wt[j]=exp(-c.r*abs(r[j])/.2);
                den+=wt;g=g+u*(wt*r);
            }else{
                if constexpr(M==PC||M==Free)res[i]=u*r;
                if constexpr(M==Compact||M==Flex)if(k)r-=proj*inner(u,d);
                g=g+u*r;
            }
        }
        if constexpr(M==GN||M==LM||M==Robust){
            w=w+mat.solve(g)*fill(M==LM?1.:1.3*c.beta);
        }else{
            if constexpr(M==Weighted)g=g*(1./den);
            else g=g*fill(.2);
            if constexpr(M==Compact||M==Flex||M==NoProj){
                if(k)g=g+d*gain+(w-p)*(last*(M==Flex?fill(m.c[k-1].extra):gain));
                last=l;
            }
            X next=(w+g*fill(c.beta)+p*l)*(1./(1.+l));d=next-w;
            if(k+1<prefix){
                if constexpr(M==PC||M==Free)for(int i=0;i<5;i++)
                    h[i]=res[i]*fill(c.beta*(M==Free?c.alpha2:c.alpha))-d*fill(c.alpha);
                if constexpr(M==Global||M==Weighted)h[0]=g*fill(c.beta*c.alpha2)-d*fill(c.alpha);
            }
            w=next;
        }
    }
    W e{};
    for(int i=0;i<5;i++){W r=mag(w-vec(z.A[i]))-z.y[i];e+=r*r;}
    double best=_mm512_reduce_min_pd(e);
    W weights;
    for(int j=0;j<8;j++)weights[j]=exp((best-e[j])/(5*m.temp[prefix-1]));
    double total=sum8(weights);
    return V{sum8(weights*mag(w-vec(z.Q[0]))),sum8(weights*mag(w-vec(z.Q[1]))),sum8(weights*mag(w-vec(z.Q[2])))}/total;
}
template<int M> void batch8(const Window* z,int n,const Pars& m,int prefix,V* out){
    for(int i=0;i<n;i++)out[i]=predict8<M>(z[i],m,prefix);
}
static Kernel lanes[]={batch8<PC>,batch8<PC>,batch8<Free>,batch8<Global>,batch8<Weighted>,batch8<Local>,batch8<Closed>,batch8<Multi>,batch8<GN>,batch8<Robust>,batch8<LM>,batch8<Compact>,batch8<NoProj>,batch8<Flex>};
extern "C" __declspec(dllexport) double execute(int simd,int mode,const Window* z,int n,const Pars *params,int k,V* out){
    auto fn=simd?lanes[mode]:lut[mode];
    auto t=chrono::steady_clock::now();
    fn(z,n,*params,k,out);
    return chrono::duration<double,micro>(chrono::steady_clock::now()-t).count()/n;
}
