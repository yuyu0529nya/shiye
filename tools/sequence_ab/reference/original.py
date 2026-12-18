"""Additional transfer test: reconstruct the complete original 100-note membership."""
from score import *
def replay():
    guard(True)
    pool=np.load('mid/pool.npy')
    front=np.load('mid/front.npy')
    d=base.load('public','seq')
    require(np.array_equal(d['pool'],pool),'pool')
    model=lgb.Booster(model_file=str(OLD/'final.txt'))
    old100=[]
    for sl in base.chunks(len(pool)):
        ids,x=base.values('public',d,'seq',sl,front)
        old100.append(base.order(ids,x,100,model))
    calibrate.OLD=W
    new=lgb.Booster(model_file=str(J/'cal-joint.txt'))
    x,checkpool,_,_=calibrate.features('public','seq',bank(),nets('joint'))
    require(np.array_equal(checkpool,pool),'front input')
    score=.75*base.predict(new,x)+.25*x[:,:,0]
    new100,values=rank100(pool,front,score)
    np.savez('public-exact.npz',u=d['u'],t=d['t'],old=np.vstack(old100),new=new100,score=values)
    print('original slate',len(pool))
if __name__=='__main__':replay()
