import numpy as np
from actor import SHAPE,action
from drive import Drive
from ground import Road
from trial import trial

if __name__=='__main__':
    a,b,c=Road(2000000100),Road(2000000100),Road(2000000101)
    assert np.array_equal(a.height,b.height) and np.array_equal(a.xy,b.xy)
    assert not np.array_equal(a.xy,c.xy) and not np.array_equal(a.height,c.height)
    assert np.max(abs(a.xy[:,1]-c.xy[:,1]))>1
    assert np.all(np.diff(a.xy[:,0])>0) and len(a.route())>50
    w=np.arange(21).reshape(SHAPE)*.1
    e=Drive(2000000100,w)
    ob=e.obs.copy()
    before=action(w,ob)
    e.m.hfield_data[:]=0;e.d.sensordata[:]=1e6
    np.testing.assert_array_equal(before,action(w,e.obs))
    for mode in ('blind','legacy','hold'):
        r=trial((2000000100,2,w*0,mode,False))
        assert np.isfinite(r).all()
    print('Deterministic terrain, different road geometry, blind-only inputs and controller modes OK.')
    from server import fresh
    for level in range(3):
        vals=[fresh(level) for _ in range(4)]
        assert all(2_000_000_000<=v<3_000_000_000 and v%3==level for v in vals)
        q=Road(vals[0]);assert q.level==level and q.bends>=2
        assert (q.finish>40)==bool(level)
        assert np.isfinite(q.height).all()
    print('All driving-map difficulty bands are outside training and validation.')
