"""Independent terrain stress suite. Keep the original weights and input fields frozen."""
from train import *
NAMES=['平路接缓坡','起伏坡道','横坡与车辙坑','坡顶接下坡','连续错列坑洼','斜坡沟坎']
def bump(x,y,cx,cy,rx,ry):
    return np.exp(-((x-cx)/rx)**2-((y-cy)/ry)**2)
class MixedGround(Ground):
    def deck(self,x,y):
        s=(x-2.5);k=self.kind;v=self.v;side=self.side
        # Bound the ramp outside the tested driving corridor.
        ramp=rise(s/10.)
        slope=rise((s+.2)/4.)
        base=super().deck(x,y)
        grades=[.38,.64,.29,.26,.36,.73]
        cross=[.012,.045,.112,.050,.052,.125]
        base=base+v[0]*grades[k]*ramp+side*v[1]*cross[k]*np.clip(y,-4,4)*slope
        waves=[.03,.23,.07,.54,.11,.23]
        base+=v[2]*waves[k]*np.sin((s-.3)*np.pi/5.6)*rise(s/2.5)*rise((14-x)/2.6)
        # Rounded offset hollows, including one in a wheel track downstream of the main excavation.
        am=[.07,.16,.22,.13,.26,.20][k]*v[3]
        base-=am*bump(x,y,8.4+v[4],-side*1.15,1.20,.94)
        base-=.72*am*bump(x,y,10.5-v[4],side*1.25,.98,1.14)
        base+=.46*am*bump(x,y,6.8+v[4],-side*1.5,1.42,1.04)
        base-=v[3]*(.15+.035*k)*bump(x,y,3.7+v[4],side*3.25,1.1,1.01)
        return base
def site_case(seed):
    g=MixedGround(*astuple(sample(seed)))
    g.kind=seed%6;rng=np.random.default_rng(404000+seed)
    g.v=np.r_[rng.uniform(.80,1.20,4),rng.uniform(-.47,.47)]
    g.survey=g.height(*np.meshgrid(X,Y))
    return g
def grid_height(g,x,y):
    ix=np.clip((x+5)*8,0,159.999);iy=np.clip((y+6)*8,0,95.999)
    i=ix.astype(int);j=iy.astype(int);fx=ix-i;fy=iy-j;z=g.survey
    return ((1-fy)*((1-fx)*z[j,i]+fx*z[j,i+1])+fy*((1-fx)*z[j+1,i]+fx*z[j+1,i+1]))
def reference(g,x,y):
    # Interpolate the bank level over the known excavation; the swinging tire stays above it.
    h=grid_height(g,x,y);half=g.width/2+.23
    x1=np.full_like(x,g.x-half);x2=x1+2*half
    cut=(abs(x-g.x)<half)&(y*g.side>g.inner-.13)
    k=np.clip((x-x1)/(2*half),0,1)
    return np.where(cut,(1-k)*grid_height(g,x1,y)+k*grid_height(g,x2,y),h)
def one_mixed(seed):
    g=site_case(seed);a=predict(features(g),dict(np.load(ROOT/'policy.npz')));mode,z=unpack(a)
    h=g.height(*np.meshgrid(X,Y));assert h.min()>-2 and h.max()<2
    w=World(g);*_,st,ld=simulated(w,mode,z);r,info=check_score(w,mode,st,ld)
    xyz=ld[:,4:16].reshape(-1,4,3)
    x,y=xyz[:,:,0],xyz[:,:,1]
    wh=g.height(x,y);x0,y0=st[:,1],st[:,2];ds=.05
    sx=(g.deck(x0+ds,y0)-g.deck(x0-ds,y0))/(2*ds)
    sy=(g.deck(x0,y0+ds)-g.deck(x0,y0-ds))/(2*ds)
    return dict(seed=seed,kind=g.kind,action=a,reward=r,max_grade_deg=float(np.degrees(np.arctan(np.hypot(sx,sy))).max()),ground_spread_m=float(np.ptp(wh,axis=1).max()),**info)
if __name__=='__main__':
    with ProcessPoolExecutor(24) as pool:r=list(pool.map(one_mixed,range(62010,62154)))
    (ROOT/'mixed_results.json').write_text(json.dumps(r,indent=2))
    print(Counter((i['kind'],i['ok']) for i in r),flush=True)
