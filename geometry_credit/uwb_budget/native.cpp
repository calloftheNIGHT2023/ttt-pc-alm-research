// Single-threaded binary64 solver kernels. No allocations inside a window.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <chrono>
using namespace std;
struct V{
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double a)const{return {x*a,y*a,z*a};}
    V operator/(double a)const{return {x/a,y/a,z/a};}
};
static inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline double sq(V a){return dot(a,a);}
static inline double len(V a){return sqrt(sq(a));}
static inline V unit(V a,double r){return r>1e-10?a/r:V{1.,0.,0.};}
static inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
struct Window{V A[5]; double y[5]; V Q[3];};
static_assert(sizeof(Window)==29*sizeof(double));
struct Ctrl{double b,v,beta,alpha,alpha2,extra,r;};
struct Pars{Ctrl c[8];double temp[4],lambda;};
static_assert(sizeof(Pars)==61*sizeof(double));
static inline void init(const Window& z,V* P){
    V a=z.A[0],b=z.A[1],c=z.A[2],e=unit(b-a,len(b-a)),t=cross(e,c-a),n=unit(t,len(t)),f=cross(n,e);
    double a2=z.y[0]*z.y[0];
    double u=(a2-z.y[1]*z.y[1]+sq(b-a))/(2*len(b-a));
    double v=(.5*(a2-z.y[2]*z.y[2]+sq(c-a))-u*dot(c-a,e))/max(1e-10,dot(c-a,f));
    V p=a+e*u+f*v, o=(a+b+c)/3.;
    double h2=0;
    for(int i=0;i<3;i++)h2+=z.y[i]*z.y[i]-sq(z.A[i]-p);
    V h=n*sqrt(clamp(h2/3.,.0225,16.));
    p=o+(p-o)*(6./max(6.,len(p-o)));
    P[0]=p+h;P[1]=p-h;P[2]=p+h*.5;P[3]=p-h*.5;P[4]=p+h*1.5;P[5]=p-h*1.5;
    P[6]=p+e*.35+h;P[7]=p+e*.35-h;
}
// SPD factorization, one solve per 3-D GN step. Closed/multi reuse a common factor.
struct SPD{
    double a,b,c,d,e,f;
    SPD(double l):a(l),b(0),c(0),d(l),e(0),f(l){}
    void add(V u,double wt=1.){
        V k=u*wt;
        a+=k.x*u.x;b+=k.x*u.y;c+=k.x*u.z;d+=k.y*u.y;e+=k.y*u.z;f+=k.z*u.z;
    }
    void factor(){
        a=1./sqrt(a); b*=a;c*=a;d=1./sqrt(d-b*b);e=(e-b*c)*d;f=1./sqrt(f-c*c-e*e);
    }
    V solve(V q)const{
        double x=q.x*a,y=(q.y-x*b)*d,z=(q.z-x*c-y*e)*f;
        z*=f; y=(y-e*z)*d; x=(x-b*y-c*z)*a;
        return {x,y,z};
    }
};
enum Mode {PC,Vector,Free,Global,Weighted,Local,Closed,Multi,GN,Robust,LM,Compact,NoProj,Flex,Transfer,Drop};
template<int M> static inline V adapt(const Window& z,V p,const Pars& m,int K){
    V w=p,d={},h[5]={};
    double prev=0.,last=0.;
    for(int k=0;k<K;k++){
        const Ctrl &c=m.c[k];
        const double l=(M==LM)?m.c[0].r:exp(clamp(c.b+c.v*prev,-9.,3.));
        SPD mat(l);
        V g={},pr={},res[5];double sum=0.,total=0.;
        for(int i=0;i<5;i++){
            V q=w;
            if constexpr(M==PC||M==Vector)q=q-h[i];
            if constexpr(M==Free)q=q+d*c.extra-h[i];
            if constexpr(M==Global||M==Weighted)q=q+d*c.extra-h[0];
            V x=q-z.A[i];
            double L=len(x),r=z.y[i]-L;V u=unit(x,L);
            sum+=r*r;
            if constexpr(M==GN||M==Robust||M==LM){
                double wt=1.;
                if constexpr(M==Robust)wt=1./(1.+r*r/(c.r*c.r));
                mat.add(u,wt);g=g+u*(r*wt);
            } else {
                V delta=u*r;
                if constexpr(M==PC||M==Vector||M==Free)res[i]=delta;
                if constexpr(M==Weighted){
                    double wt=exp(-c.r*abs(r)/.2);g=g+delta*wt;total+=wt;
                } else g=g+delta;
                if constexpr(M==Compact||M==Transfer||M==Flex)pr=pr+u*dot(u,d);
            }
        }
        if constexpr(M!=LM)if(k+1<K)prev=log(.01+sum/5.);
        if constexpr(M==GN||M==Robust||M==LM){
            mat.factor();w=w+mat.solve(g)*((M==LM)?1.:1.3*c.beta);
        } else {
            if constexpr(M==Weighted)g=g/total;else g=g/5.;
            if constexpr(M>=Compact){
                if(k){
                    const Ctrl& before=m.c[k-1];
                    g=g+d*before.alpha+(w-p)*(((M==Flex)?before.extra:before.alpha)*last);
                    if constexpr(M!=NoProj&&M!=Drop)g=g-pr*(((M==Flex)?before.alpha2:before.alpha)/5.);
                }
                last=l;
            }
            V nw=(w+g*c.beta+p*l)/(1.+l);
            d=nw-w;
            if(k+1<K){
                if constexpr(M==PC||M==Vector||M==Free){
                    for(int i=0;i<5;i++)h[i]=res[i]*(c.beta*((M==Free)?c.alpha2:c.alpha))-d*c.alpha;
                }
                if constexpr(M==Global||M==Weighted)h[0]=g*(c.beta*c.alpha2)-d*c.alpha;
            }
            w=nw;
        }
    }
    return w;
}
template<int M> static inline V predict(const Window& z,const Pars& m,int prefix){
    constexpr int L=(M==Closed?1:8);
    V P[8]; if constexpr(M!=Closed)init(z,P);
    if constexpr(M==Closed||M==Multi){
        V o={},rhs={};
        for(auto u:z.A)o=o+u;
        o=o/5.;
        SPD mat(m.lambda);
        for(int i=0;i<5;i++){
            V u=z.A[i]-o;
            mat.add(u);rhs=rhs+u*(.5*(sq(u)-z.y[i]*z.y[i]));
        }
        mat.factor();
        for(int j=0;j<L;j++)P[j]=o+mat.solve(rhs+((M==Closed)?V{}:(P[j]-o)*m.lambda));
    } else {
        for(int j=0;j<L;j++)P[j]=adapt<M>(z,P[j],m,1<<prefix);
    }
    double err[L]={},best=1e300;
    if constexpr(L>1)for(int j=0;j<L;j++){
        for(int i=0;i<5;i++){double e=len(P[j]-z.A[i])-z.y[i];err[j]+=e*e;}
        best=min(best,err[j]);
    }
    V out={};double sum=0.;
    for(int j=0;j<L;j++){
        double a=(L==1?1.:exp((best-err[j])/(5*m.temp[prefix])));
        out=out+V{len(P[j]-z.Q[0]),len(P[j]-z.Q[1]),len(P[j]-z.Q[2])}*a;
        sum+=a;
    }
    return out/sum;
}
template<int M> void batch(const Window* data,int count,const Pars& m,int p,V* out){
    for(int i=0;i<count;i++)out[i]=predict<M>(data[i],m,p);
}
using Kernel=void(*)(const Window*,int,const Pars&,int,V*);
static Kernel lut[]={batch<PC>,batch<PC>,batch<Free>,batch<Global>,batch<Weighted>,batch<Local>,batch<Closed>,batch<Multi>,batch<GN>,batch<Robust>,batch<LM>,batch<Compact>,batch<NoProj>,batch<Flex>,batch<Compact>,batch<NoProj>};
extern "C" __declspec(dllexport) double invoke(int mode,const Window* a,int n,const Pars* m,int p,V* out){
    auto fn=lut[mode];
    auto t=chrono::steady_clock::now();
    fn(a,n,*m,p,out);
    return chrono::duration<double,micro>(chrono::steady_clock::now()-t).count()/n;
}
