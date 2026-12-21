#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
using std::vector;
constexpr double INF=std::numeric_limits<double>::infinity();
struct Pixel { float z, bank, pit, grade, rim, rollpit, rock; };
struct Sample {int at; double fx,fy;};
struct Grid {
    const Pixel* data; int w,h;
    bool index(double x,double y,Sample& s) const {
        if(x<0 || y<0 || x>=w-1 || y>=h-1)return false;
        int ix=(int)x,iy=(int)y;s={iy*w+ix,x-ix,y-iy};return true;
    }
    double get(Sample s,float Pixel::*field) const {
        auto p=data+s.at; double a=p[0].*field,b=p[1].*field,c=p[w].*field,d=p[w+1].*field;
        return (1-s.fy)*(a+(b-a)*s.fx)+s.fy*(c+(d-c)*s.fx);
    }
};
struct Point {double x,y;};
struct Step {int dest,mode,pace;double begin,end,seconds;std::array<double,7> features;};
extern "C" int route(const float* raster,int w,int h,double res,double x0,double y0,
                     double ax,double ay,double cx,double cy,double D,int n,double band,int lane0,int L,
                     const int* jumps,int J,const double* cost,const double* correction,const double* actor,double* out){
    Grid grid{reinterpret_cast<const Pixel*>(raster),w,h};
    const int middle=-lane0;if(middle<0||middle>=L)return 0;
    double length=D/n;int K=(int)std::ceil(length/.15)+1;
    const double wx[]={2.42,2.42,-2.31,-2.31},wy[]={1.62,-1.62,1.26,-1.26};
    const double rx[]={.27,.27,-.50,-.50},ry[]={.471,-.471,.398,-.398};
    const double bx[]={-2.9,-2.9,0,1.3,1.3},by[]={1.05,-1.05,0,.7,-.7};
    vector<Point> points(J*K*9);vector<double> turn(J),extra(J);
    for(int j=0;j<J;j++){
        double delta=band*jumps[j],prev=0;
        for(int k=0;k<K;k++){
            double u=(double)k/(K-1),s=u*length,y=delta*u*u*(3-2*u);
            double ang=std::atan(delta*6*u*(1-u)/length),c=std::cos(ang),sn=std::sin(ang);
            turn[j]=std::max(turn[j],std::abs(ang));if(k)extra[j]+=std::hypot(length/(K-1),y-prev)-length/(K-1);prev=y;
            for(int v=0;v<9;v++){
                double x=s+(v<4?wx[v]+rx[v]*(c-1)-ry[v]*sn:bx[v-4]);
                double yy=y+(v<4?wy[v]+rx[v]*sn+ry[v]*(c-1):by[v-4]);
                points[(j*K+k)*9+v]={(x*cx-yy*cy)/res,(x*cy+yy*cx)/res};
            }
        }
    }
    vector<double> next(L,INF),prev(L),hnext(L,INF),hprev(L);next[middle]=0;hnext[middle]=0;
    vector<Step> policy(n*L);
    for(int row=n-1;row>=0;row--){
        std::fill(prev.begin(),prev.end(),INF);std::fill(hprev.begin(),hprev.end(),INF);
        #pragma omp parallel for num_threads(6) schedule(dynamic,2) if(L>=18)
        for(int lane=0;lane<L;lane++){
            double y=(lane+lane0)*band;if(std::abs(y)>row*4.5+.001)continue;
            double gx=(ax-x0+row*length*cx-y*cy)/res,gy=(ay-y0+row*length*cy+y*cx)/res;
            for(int j=0;j<J;j++){
                int to=lane+jumps[j];if(to<0||to>=L||!std::isfinite(next[to])||turn[j]>=.62)continue;
                bool ok[]={true,jumps[j]==0,jumps[j]==0};double first[]={-1,-1},last[]={-1,-1};
                double pmax[4]={},grade=0,spread=0,up[3]={},art[3]={},oldmean[3]={},oldrel[3][4]={};
                for(int k=0;k<K&&(ok[0]||ok[1]||ok[2]);k++){
                    double ht[4],bank[4],s=k*length/(K-1);bool safe=true;
                    for(int v=0;v<9;v++){
                        auto q=points[(j*K+k)*9+v];Sample loc;
                        if(!grid.index(gx+q.x,gy+q.y,loc)){safe=false;break;}
                        double z=grid.get(loc,&Pixel::z);double gr=grid.get(loc,&Pixel::grade);
                        if(!std::isfinite(z)||gr>=.38){safe=false;break;}
                        grade=std::max(grade,gr);if(v>=4)continue;
                        ht[v]=z;bank[v]=grid.get(loc,&Pixel::bank);double dip=grid.get(loc,&Pixel::pit);
                        pmax[v]=std::max(pmax[v],dip);
                        if(v<2 && dip>.085){if(first[v]<0)first[v]=s;last[v]=s;}
                        if(dip>=.155||grid.get(loc,&Pixel::rim)>=.105){
                            ok[0]=false;if(v!=0)ok[1]=false;if(v!=1)ok[2]=false;
                        }
                        if(ok[0] && (grid.get(loc,&Pixel::rollpit)>=.15||grid.get(loc,&Pixel::rock)>=.60))ok[0]=false;
                    }
                    if(!safe){ok[0]=ok[1]=ok[2]=false;break;}
                    auto mm=std::minmax_element(bank,bank+4);spread=std::max(spread,*mm.second-*mm.first);
                    if(spread>=.72){ok[0]=ok[1]=ok[2]=false;break;}
                    for(int m=0;m<3;m++)if(ok[m]){
                        double heights[4];std::copy(ht,ht+4,heights);if(m)heights[m-1]=bank[m-1];
                        double mean=(heights[0]+heights[1]+heights[2]+heights[3])*.25;
                        if(k)up[m]+=std::max(0.,mean-oldmean[m]);oldmean[m]=mean;
                        for(int v=0;v<4;v++){double rel=heights[v]-mean;if(k)art[m]+=std::abs(rel-oldrel[m][v]);oldrel[m][v]=rel;}
                    }
                }
                for(int m=0;m<3;m++)if(ok[m]){
                    double step=m>0,begin=m?first[m-1]:0,end=m?last[m-1]:length;
                    if(m&&(pmax[m-1]<=.115||end-begin>=2.||begin<=1.15||end>=length-1.5))continue;
                    std::array<double,7> wf={length/10,extra[j],up[m],art[m],turn[j],step,step*(end-begin)};
                    double base=0;for(int v=0;v<7;v++)base+=cost[v]*wf[v];base=std::max(base,1.);
                    double dy=std::abs(jumps[j]*band),gap=0;
                    for(int v=0;v<4;v++)if(v!=m-1)gap=std::max(gap,pmax[v]);
                    double f[]={dy*dy/9,grade*3,spread,gap*3,step,std::abs((to+lane0)*band)/std::max(10.,D),step*std::max(0.,end-begin)/2,dy/3,std::min(20.,hnext[to])};
                    double tie=0;for(int v=0;v<9;v++)tie+=actor[v]*f[v];
                    hprev[lane]=std::min(hprev[lane],hnext[to]+dy*.27+step*.7);
                    double sec[]={turn[j]>std::atan(.45)?45.:36.,m?32.:(turn[j]>.50?39.:(turn[j]>.29?33.:26.)),m?40.:(turn[j]>.50?46.:38.)};
                    for(int p=0;p<3;p++){
                        auto cc=correction+p*3;double e=base*(1+cc[0]+cc[1]*turn[j]+cc[2]*step);
                        double value=next[to]+.5*e/90+.5*sec[p]/36-1e-7*std::clamp(tie,-100.,100.);
                        if(value<prev[lane]){prev[lane]=value;policy[row*L+lane]={to,m,p,begin,end,sec[p],wf};}
                    }
                }
            }
        }
        prev.swap(next);hprev.swap(hnext);
    }
    if(!std::isfinite(next[middle]))return 0;
    int lane=middle;
    for(int row=0;row<n;row++){
        auto v=policy[row*L+lane];double* dst=out+row*14;
        dst[0]=(lane+lane0)*band;dst[1]=(v.dest+lane0)*band;dst[2]=v.mode;dst[3]=v.begin;dst[4]=v.end;dst[5]=v.pace;dst[6]=v.seconds;
        std::copy(v.features.begin(),v.features.end(),dst+7);lane=v.dest;
    }
    return n;
}
