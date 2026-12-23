"""Decision layer. Angles are pre-action q only, never simulator velocity."""
import numpy as np
from dataclasses import dataclass
@dataclass(frozen=True)
class Observation:
    t: float
    q: np.ndarray
    rgb: dict
def whitelist(packet):
    q=np.asarray(packet['q'],float)
    t=float(packet['t'])
    if q.shape!=(52,) or not np.isfinite(q).all() or not np.isfinite(t):
        raise ValueError('invalid joint observation')
    rgb=packet.get('rgb',{})
    names=('cam_overhead','cam_stereo_left','cam_stereo_right','cam_wrist_right','cam_wrist_left')
    return Observation(t,q.copy(),{name:rgb[name] for name in names if name in rgb})
def rate(now,last):
    if last is None:return np.zeros_like(now.q)
    dt=now.t-last.t
    if abs(dt-.05)>1.e-6:raise ValueError('non-consecutive')
    return (now.q-last.q)/dt
class Gate:
    def __init__(self):
        self.reset()
    def reset(self):
        self.nodes=None
        self.hit=0
        self.stable=0
        self.response=np.zeros(3,int)
        self.age=0
    def check(self,node,q,prev,issued,goal,start,final,arm_ok):
        if self.nodes!=node:
            self.hit=self.stable=0
            self.nodes=node
        self.age+=1
        error=q-goal
        j=int(np.abs(error).argmax())
        m=abs(error[j])
        self.hit=self.hit+1 if m<.025 else 0
        moved=((q-start)*np.sign(final-start))[:12].reshape(3,4).max(1)>.03
        self.response=(self.response+1)*moved
        settled=np.abs(q-prev).max()<.004
        self.stable=self.stable+1 if settled else 0
        command=np.max(abs(issued-final))<.025
        base=bool(command and arm_ok and self.response.min()>=3 and self.age>=10)
        normal=base and self.hit>=3
        blocked=(start-q)*np.sign(start-final)
        load=((final-q)*np.sign(final-start))[:12].reshape(3,4).max(1)
        # Only permit a guarded test lift. Evidence of tracking resistance alone
        # never authorizes transport or release.
        alternate=base and self.stable>=4 and m<.085 and load[0]>.003 and load[1:].max()>.003 and np.min(blocked[:12])>-.02
        return dict(j=j,error=float(error[j]),count=int(self.hit),stable=int(self.stable),motion=int(self.response.min()),base=base,original=bool(normal),alternative=bool(normal or alternate))
def test():
    base=np.zeros(20)
    end=base+.15
    # Keep the boundary at exactly representable comparison input.
    end[0]=0
    def trial(seq):
        g=Gate()
        out=[]
        for t,(n,x) in enumerate(seq):
            q=end.copy()
            q[0]=x
            out.append(g.check(n,q,q,end,end,base,end,True)['count'])
        return out
    assert trial([(0,.0249),(0,.02499),(0,.025),(0,.0251),(0,0),(1,0),(1,0),(1,0)])==[1,2,0,0,1,1,2,3]
    g=Gate()
    for _ in range(12):a=g.check(0,end,end,end,end,base,end,True)
    assert a['original']
    g.reset()
    assert g.hit==0
    x=whitelist(dict(q=np.zeros(52),t=0))
    assert not rate(x,None).any()
    for junk in ({},{'seed':3,'force':np.nan,'future':'unknown','layout':2,'dq':[100]*52,'rgb':{'bad':0}}):
        y=whitelist(dict(q=np.full(52,.003),t=.05,**junk))
        assert np.allclose(rate(y,x),.06) and not y.rgb
        for q,t in [(np.full(52,np.nan),.05),(np.ones(52),.10)]:
            try:rate(whitelist(dict(q=q,t=t,**junk)),x)
            except ValueError:continue
            raise AssertionError('bad sample accepted')
    print('gate boundaries, reset, frame alignment and whitelist OK')
if __name__=='__main__':test()
