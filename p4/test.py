"""Measured sample and nominal gate unit cases."""
from .control import *
from .planner import make
from .gate import test
test()
def replay(offset):
    end=np.zeros(20)+.18
    start=end*0
    q=np.tile(end,(18,1))
    q[9:11,0]-=.04
    gate=Gate()
    return [gate.check(1,q[j+offset],q[j-1+offset],end,end,start,end,True)['original'] for j in range(1,16)]
assert replay(0).index(True)==12 and replay(1).index(True)==11
g=Gate()
end=np.full(20,.21)
q=end.copy()
q[[0,4]]-=.04
for i in range(11):
    m=g.check(1,q,q,end,end,end*0,end,True)
assert not m['original'] and m['alternative']
q[0]-=.07
for i in range(10):m=g.check(1,q,q,end,end,end*0,end,True)
assert not m['alternative']
from .gate import Observation
for s in [0,1]:
    q=np.r_[home.flatten(),np.tile(np.r_[.1,np.zeros(19)],2)]
    packet=Observation(0,q,{})
    u=q[12:32]
    assert not valid(packet,None,s,home[s],u,200)
    for j,delta,expected in [(6*s,.059,'arm_speed'),(12+s*20,.24,'digit_speed'),(6*(1-s),.006,'passive_arm'),(12+(1-s)*20,.007,'passive_fingers')]:
        changed=q.copy()
        changed[j]+=delta
        assert valid(Observation(.05,changed,{}),packet,s,home[s],u,200)==expected
    for bad in [{},{'seed':99,'true_pose':np.inf,'dq':1,'contact':99,'future':True}]:
        obs=dict(t=0,q=q,rgb={},**bad)
        p=Policy(obs,s,0,0,0,0,np.array([.10,0,0]),535)
        assert p.cause=='vision'
    assert config(s,0,1) is None and config(s,1,1) is not None
    assert valid(packet,None,s,home[s],u+.09,200)=='overload_proxy'
print('time shift, probe exceptions, action interlocks, reject/missing, metadata tests passed')
