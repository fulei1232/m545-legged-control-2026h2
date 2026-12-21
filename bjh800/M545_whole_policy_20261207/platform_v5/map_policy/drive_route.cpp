// Continuous footprint checks on a heading lattice anchored at the clicked start.
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <vector>
#include <algorithm>
struct Pose {double x,y,a;};
constexpr int H=32;
constexpr double pi=3.141592653589793, cell=.5, da=2*pi/H;
double wrap(double a){return std::remainder(a,2*pi);}
struct Footprint {
    std::array<std::array<double,2>,19> xy;
    bool set(Pose v,double steering,double curvature){
        constexpr double x[]={2.42,2.42,-2.31,-2.31,-2.9,-2.9,0,1.3,1.3,.44,.44,.75,.75,1.02,1.02,1.8,1.8,2.1,2.1};
        constexpr double y[]={1.62,-1.62,1.26,-1.26,1.05,-1.05,0,.85,-.85,.95,-.95,.95,-.95,.95,-.95,.88,-.88,1.02,-1.02};
        constexpr double rx[]={.27,.27,-.50,-.50}, ry[]={.471,-.471,.398,-.398};
        double c=cos(v.a),s=sin(v.a);
        for(size_t k=0;k<xy.size();k++){
            double xx=x[k],yy=y[k];
            if(k<4 && (steering!=0 || curvature!=0)){
                double a=atan2(tan(steering)+curvature*xx,1-curvature*yy);
                if(fabs(a)>.78)return false;
                xx+=rx[k]*(cos(a)-1)-ry[k]*sin(a);
                yy+=rx[k]*sin(a)+ry[k]*(cos(a)-1);
            }
            xy[k]={v.x+c*xx-s*yy,v.y+s*xx+c*yy};
        }
        return true;
    }
};
struct Edge {
    bool ready=false;
    double spacing=0;
    std::vector<Footprint> frames;
    void set(double dx,double dy,double yaw,double dh){
        ready=true;double L=hypot(dx,dy),course=atan2(dy,dx);
        int gear=cos(course-yaw)>=0?1:-1;
        if(gear<0)course=wrap(course+pi);
        double curv=gear*dh/std::max(.001,L);
        if(fabs(curv)>.19||fabs(wrap(course-yaw))>.49||fabs(wrap(course-yaw-dh))>.49)return;
        int n=std::max(1,int(ceil(L/.16)));spacing=L/n;frames.resize(n+1);
        for(int j=0;j<=n;j++){
            double f=double(j)/n,a=yaw+dh*f;
            if(!frames[j].set({dx*f,dy*f,a},wrap(course-a),curv)){frames.clear();return;}
        }
    }
};
struct Terrain {
    const float* p; int w,h; double res,x0,y0; bool articulated=false;
    bool check(double x,double y,const Footprint& frame,double& mean,double* wheel=nullptr) const{
        double ht[4];mean=0;
        for(size_t k=0;k<frame.xy.size();k++){
            double gx=(x+frame.xy[k][0]-x0)/res,gy=(y+frame.xy[k][1]-y0)/res;
            if(gx<0||gy<0||gx>=w-1||gy>=h-1)return false;
            int i=int(gx),j=int(gy);double fx=gx-i,fy=gy-j;
            auto q=p+7*(j*w+i);
            auto get=[&](int n){return (1-fy)*((1-fx)*q[n]+fx*q[7+n])+fy*((1-fx)*q[7*w+n]+fx*q[7*w+7+n]);};
            double z=get(0);if(!std::isfinite(z))return false;
            if(k<4){
                if(get(2)>=.155||get(5)>=.15)return false;
                double rim=get(4);
                if(!articulated && (get(3)>=.38||rim>=.105||get(6)>=.60))return false;
                ht[k]=articulated?z+rim:get(1);mean+=ht[k]*.25;
                if(wheel)wheel[k]=ht[k];
            }else{
                // Compare terrain elevation with nominal underbody clearance, leaving articulation margin.
                double limit=mean+.49;
                if(k<6)limit=std::min(ht[k-2]+.23,mean+.27);
                else if(k==7||k==8)limit=std::min(ht[k-7],mean)+.29;
                else if(k>=15)limit=std::min(ht[(k-15)%2],mean)+.23;
                if(z>limit)return false;
            }
        }
        auto mm=std::minmax_element(ht,ht+4);
        if(!articulated)return *mm.second-*mm.first<.72;
        double warp=(ht[0]-ht[1]-ht[2]+ht[3])*.25;
        constexpr double rest[]={.39,.39,-.344,-.344},arm[]={1.13,1.13,-1.63,-1.63};
        for(int k=0;k<4;k++){
            double q=rest[k]-(.68*(ht[k]-mean)+.32*((k==0||k==3)?warp:-warp))/arm[k];
            if(q<(k<2?-.26:-.77)||q>(k<2?.76:.20))return false;
        }
        return *mm.second-*mm.first<1.24;

    }
    bool pose(Pose v,double,double,double& mean,double&) const{
        Footprint f;f.set({0,0,v.a},0,0);return check(v.x,v.y,f,mean);
    }
    bool sweep(Pose a,const Edge& edge,double& up) const{
        double last=0,z,wh[4],previous[4];up=0;
        for(size_t j=0;j<edge.frames.size();j++){
            if(!check(a.x,a.y,edge.frames[j],z,wh))return false;
            if(articulated){
                if(j)for(int k=0;k<4;k++){
                    auto& now=edge.frames[j].xy[k];auto& old=edge.frames[j-1].xy[k];
                    if(fabs(wh[k]-previous[k])>.70*hypot(now[0]-old[0],now[1]-old[1])+.004)return false;
                }
            }
            if(j){
                double bank=fabs(wh[0]+wh[2]-wh[1]-wh[3])/5.76;
                double variation=0;
                for(int k=0;k<4;k++)variation+=fabs(wh[k]-previous[k])*.25;
                up+=std::max(0.,z-last)+.35*variation+edge.spacing*std::max(0.,bank-.045);
            }
            std::copy(wh,wh+4,previous);last=z;
        }
        return !edge.frames.empty();
    }
    bool edge(Pose a,Pose b,double& up) const{
        Edge e;e.set(b.x-a.x,b.y-a.y,a.a,wrap(b.a-a.a));return sweep(a,e,up);
    }
};
extern "C" void parking_map(const float*p,int w,int h,double res,double ox,double oy,int stride,unsigned char*out){
    Terrain g{p,w,h,res,ox,oy,true},rolling{p,w,h,res,ox,oy,false};std::array<Footprint,H> fps;
    for(int k=0;k<H;k++)fps[k].set({0,0,k*da},0,0);
    for(int j=0;j<h;j+=stride)for(int i=0;i<w;i+=stride){
        double z;*out=0;
        for(auto& f:fps)if(g.check(ox+i*res,oy+j*res,f,z)||rolling.check(ox+i*res,oy+j*res,f,z)){*out=1;break;}
        out++;
    }
}
struct Move{int dx,dy,dh;double len;std::array<Edge,2> sweep;};
struct Node{double score,g;int id;bool operator<(const Node& o)const{return score>o.score;}};
extern "C" int free_route(const float*p,int w,int h,double res,double ox,double oy,double ax,double ay,double bx,double by,const double* weights,double*out,int capacity,int articulated){
    Terrain grid{p,w,h,res,ox,oy,bool(articulated)};double m,sp;
    bool end=false;for(int k=0;k<H;k++)end|=grid.pose({bx,by,k*da},0,0,m,sp);
    if(!end)return -2;
    int xmin=int(floor((ox-ax)/cell)),ymin=int(floor((oy-ay)/cell));
    int nx=int(ceil((w-1)*res/cell))+3,ny=int(ceil((h-1)*res/cell))+3;
    auto pack=[&](int x,int y,int k){return ((y-ymin)*nx+x-xmin)*H+(k+H)%H;};
    auto unpack=[&](int state){int id=state/2;return Pose{ax+cell*(id/H%nx+xmin),ay+cell*(id/H/nx+ymin),(id%H)*da};};
    std::vector<double> gs(2*nx*ny*H,std::numeric_limits<double>::infinity());
    std::vector<int> prev(gs.size(),-2);std::priority_queue<Node> queue;
    std::array<std::vector<Move>,H> moves;
    for(int k=0;k<H;k++){
        Pose a{ax,ay,k*da};
        if(grid.pose(a,0,0,m,sp)){
            for(int rev:{0,1}){
                int id=2*pack(0,0,k)+rev;prev[id]=-1;gs[id]=0;
                double align=fabs(wrap(k*da+rev*pi-atan2(by-ay,bx-ax)));
                queue.push({hypot(bx-ax,by-ay)+.05*align+.15*rev,0,id});
            }
        }
        for(int dh=-1;dh<=1;dh++)for(double crab:{-.26,0.,.26}){
            double angle=(k+.5*dh)*da+crab;
            int dx=lround(3*cos(angle)),dy=lround(3*sin(angle));
            auto& list=moves[k];if(std::none_of(list.begin(),list.end(),[&](Move v){return v.dx==dx&&v.dy==dy&&v.dh==dh;}))
                list.push_back({dx,dy,dh,cell*hypot(dx,dy)});
        }
    }
    if(queue.empty())return -3;
    auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(36);int expanded=0;
    double finish_cost=std::numeric_limits<double>::infinity();int finish=-1;Pose parked{};
    while(!queue.empty()){
        Node n=queue.top();queue.pop();if(n.g!=gs[n.id])continue;
        if(finish>=0 && n.score>=finish_cost)break;
        if(++expanded%8==0 && std::chrono::steady_clock::now()>deadline){
            if(finish<0)return -4;
            break;
        }
        Pose a=unpack(n.id);double left=hypot(bx-a.x,by-a.y),up=0;
        if(left<=2.25){
            for(int dh:{0,-1,1}){
                Pose b{bx,by,a.a+dh*da};
                if(!grid.pose(b,0,0,m,sp))continue;
                if(left<1e-6 ? dh!=0 : !grid.edge(a,b,up))continue;
                int reverse=left<1e-6 ? n.id%2 : cos(atan2(by-a.y,bx-a.x)-a.a)<0;
                double g=n.g+left*(1+.09*reverse)+.12*abs(dh)
                         +.5*weights[2]/std::max(.1,weights[0]/10)*up;
                if(prev[n.id]>=0 && reverse!=n.id%2)g+=1.25;
                if(g<finish_cost){finish=n.id;parked=b;finish_cost=g;}
            }
        }
        int state=n.id/2,k=state%H,x=state/H%nx+xmin,y=state/H/nx+ymin;
        for(int reverse:{0,1})for(auto& v:moves[k]){
            int dx=reverse?-v.dx:v.dx,dy=reverse?-v.dy:v.dy;
            int xx=x+dx,yy=y+dy;
            if(xx<xmin||yy<ymin||xx>=xmin+nx||yy>=ymin+ny)continue;
            int id=2*pack(xx,yy,k+v.dh)+reverse;Pose b=unpack(id);
            double steer=fabs(wrap(atan2(dy,dx)+reverse*pi-(k+.5*v.dh)*da));
            double base=n.g+v.len*(1+.10*steer+.09*reverse)+.12*abs(v.dh);
            if(prev[n.id]>=0 && reverse!=n.id%2)base+=1.25;
            if(base>=gs[id])continue;
            auto& e=v.sweep[reverse];
            if(!e.ready)e.set(dx*cell,dy*cell,a.a,v.dh*da);
            if(!grid.sweep(a,e,up))continue;
            double g=base+.5*weights[2]/std::max(.1,weights[0]/10)*up;
            if(g>=gs[id])continue;
            gs[id]=g;prev[id]=n.id;
            double target=atan2(by-b.y,bx-b.x);
            queue.push({g+1.42*hypot(bx-b.x,by-b.y)+.40*fabs(wrap(target-b.a-reverse*pi)),g,id});
        }
    }
    if(finish<0)return 0;
    std::vector<Pose> path;Pose last=unpack(finish);
    if(hypot(last.x-bx,last.y-by)>1e-6)path.push_back(parked);
    for(int id=finish;id>=0;id=prev[id])path.push_back(unpack(id));
    if(int(path.size())>capacity)return -1;
    std::reverse(path.begin(),path.end());
    int j=0;for(auto v:path){out[j++]=v.x;out[j++]=v.y;out[j++]=v.a;}
    return path.size();
}

// Compare complete rolling routes on the swept wheel supports, including the return downhill.
extern "C" double rolling_cost(const float* pixels,int w,int h,double res,double ox,double oy,
                               const double* poses,int count,int articulated){
    Terrain grid{pixels,w,h,res,ox,oy,bool(articulated)};
    double cost=0,previousTurn=0,previousCurvature=0;
    int previousGear=0;
    for(int i=1;i<count;i++){
        const double *a=poses+3*(i-1),*b=a+3;
        double dx=b[0]-a[0],dy=b[1]-a[1],length=hypot(dx,dy);
        if(length<1e-8)continue;
        double course=atan2(dy,dx),dh=wrap(b[2]-a[2]);
        int gear=cos(course-a[2])>=0?1:-1;
        if(gear<0)course=wrap(course+pi);
        double curvature=gear*dh/length,turn=wrap(course-a[2]);
        if(fabs(curvature)>.190001||fabs(turn)>.490001||fabs(wrap(course-b[2]))>.490001)return INFINITY;
        if(previousGear){
            cost+=1.6*fabs(wrap(turn-previousTurn))+3.0*fabs(curvature-previousCurvature);
            if(gear!=previousGear)cost+=1.25;
        }
        previousGear=gear;previousTurn=wrap(course-b[2]);previousCurvature=curvature;
        int n=std::max(1,int(ceil(length/.16)));double ds=length/n,previous[4]={};
        Footprint last;
        for(int j=0;j<=n;j++){
            double f=double(j)/n,angle=a[2]+f*dh,z,wh[4];
            Footprint frame;
            if(!frame.set({dx*f,dy*f,angle},wrap(course-angle),curvature)||
               !grid.check(a[0],a[1],frame,z,wh))return INFINITY;
            if(j){
                double change=0;
                for(int k=0;k<4;k++){
                    double dz=fabs(wh[k]-previous[k]);
                    if(articulated && dz>.70*hypot(frame.xy[k][0]-last.xy[k][0],frame.xy[k][1]-last.xy[k][1])+.004)return INFINITY;
                    change+=dz*.25;
                }
                double bank=fabs(wh[0]+wh[2]-wh[1]-wh[3])/5.76;
                cost+=ds*(1+.09*(gear<0)+.10*fabs(turn)+9*std::max(0.,bank-.045))+5*change;
            }
            std::copy(wh,wh+4,previous);last=frame;
        }
    }
    for(int i:{0,count-1}){
        auto a=poses+3*i;double z,spread;
        if(!grid.pose({a[0],a[1],a[2]},0,0,z,spread))return INFINITY;
    }
    return cost;
}
