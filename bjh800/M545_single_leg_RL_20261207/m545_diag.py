from train import *
def one(seed):
 w=World(sample(seed));a=predict(features(w.g),dict(np.load(ROOT/'policy.npz')));pre,info=trial(w,*unpack(a));return seed,info['ok'],a
if __name__=='__main__':
 with ProcessPoolExecutor(24) as p:r=list(p.map(one,range(20000,20048)))
 print(sum(v for s,v,a in r),r)
