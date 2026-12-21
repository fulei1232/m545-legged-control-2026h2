"""Independent oblique approaches and staggered cuts, reserved for testing."""
from physics import Raster,np
def oblique(seed):
    rng=np.random.default_rng(seed);res=.20
    x,y=np.meshgrid(np.arange(-30,30.01,res),np.arange(-28,28.01,res))
    ang=rng.uniform(-np.pi,np.pi);fw=np.array([np.cos(ang),np.sin(ang)]);lat=np.array([-fw[1],fw[0]])
    d=rng.uniform(23,38);mid=rng.uniform(-3,3,2);a=mid-fw*d/2;b=mid+fw*d/2
    along=(x-a[0])*fw[0]+(y-a[1])*fw[1];side=(x-a[0])*lat[0]+(y-a[1])*lat[1]
    z=.19*np.sin(along*.27+side*.17)+.12*np.sin(side*.51)
    for i in range(4):
        u=(i+1)*d/5+rng.uniform(-1,1);v=(-1)**i*rng.uniform(.8,3)
        z+=rng.choice([-.9,.95])*np.exp(-.5*((along-u)/rng.uniform(.9,2.2))**2-.5*((side-v)/rng.uniform(.8,2))**2)
    z*=np.clip((along-2)/3,0,1)*np.clip((d-2-along)/3,0,1)
    return Raster(z,[-30,-28],res),a,b
