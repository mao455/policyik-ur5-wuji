import json,csv,re,datetime,hashlib
from pathlib import Path
import numpy as np
A=Path('artifacts')
L=Path('logs')
def read(k):return json.loads(k.read_text())
r=read(A/'test.json')
model=read(A/'frozen.json')
assert hashlib.sha256((A/'best.pt').read_bytes()).hexdigest()==model['sha256']
assert r['left']['n']==r['right']['n']==1024
logs=[(L/f'tr{k}.log').read_text() for k in (500,1500,3500)]
sec=[float(re.search('TRAINING SECONDS ([0-9.]+)',x)[1]) for x in logs]
start=[float(re.search('loaded seconds ([0-9.]+)',x)[1]) for x in logs]
t=read(L/'benchmark.json')
stop=(L/'benchmark.json').stat().st_mtime
begin=stop-t['seconds']
pids=np.loadtxt(L/'processes.csv',delimiter=',')
mem={}
for p in [808644,815220,827049]:
    mem[p]=int(pids[pids[:,1]==p,2].max())
sample=pids[(pids[:,0]>=begin)&(pids[:,0]<stop)]
usage=[]
for epoch in [500,1500,3500]:
    for row in (L/f'gpu{epoch}.csv').read_text().splitlines()[1:]:
        stamp,*items=row.split(',')
        time=datetime.datetime.strptime(stamp,"%Y/%m/%d %H:%M:%S.%f").timestamp()
        usage.append([time]+[float(i.split()[0]) for i in items])
usage=np.array(usage)
interval=usage[(usage[:,0]>=begin)&(usage[:,0]<=stop)]
out=[]
add=out.append
def nums(v):return ' / '.join(f'{i:.5g}' for i in v)
def fmt(v,n):return f'{v}/{n} ({100*v/n:.2f}%)'
def header(cols):
    add('| '+' | '.join(cols)+' |')
    add('|'+'---|'*len(cols))
def line(items):add('| '+' | '.join(map(str,items))+' |')
add('# 两侧共用一个 PolicyIK 控制器')
add(f"\n单种子 1，4096 环境按右左交替。共 344,064,000 条，每侧 172,032,000 条。每次 rollout 每侧 49,152 条，每个 minibatch 每侧 12,288 条。按弱侧连续率、双侧均值成功率、平均误差除以容差之和依次排序，选中第 {model['epoch']} 轮，SHA256 为 {model['sha256']}。测试集单次确定性评估，无纠错或重试。")
add(f"\n三段实测训练秒数 {nums(sec)}，合计 {sum(sec):.2f} 秒，含检查点和并发验证对速度的影响。启动到环境创建分别为 {nums(start)} 秒。建池 4.31 秒。正式测速区间为 201–300 轮，{t['seconds']:.3f} 秒，{t['sps']:.1f} 环境步/秒、{t['physics_sps']:.1f} 物理子步/秒、{t['epoch_sec']:.4f} 秒/轮。500、1500、3500、13000 轮按同速外推分钟数为 {nums(np.array(list(t['estimate_seconds'].values()))/60)}。")
add(f"\nRTX 4090 D 单卡，进程采样峰值 {max(mem.values())} MiB。测速期间训练进程峰值 {sample[sample[:,1]==808644,2].max():.0f} MiB，有其他计算进程并行，整卡峰值 {interval[:,1].max():.0f} MiB，利用率均值 {interval[:,3].mean():.2f}%。三段含其他负载及验证整卡采样峰值 {usage[:,1].max():.0f} MiB。整卡每 2 秒、进程每 5 秒采样，进程日志从首段约 90 轮开始。")
add('\n末秒为执行后第 88–107 拍。单题位置和朝向必须同时达标。\n')
header(['侧','容差 mm / °','末秒均值','末秒连续','曾进入'])
sides={'left':'左','right':'右','all':'合计'}
levels={'basic':'10 / 2','medium':'5 / 1','strict':'1 / 0.2'}
for side,s in sides.items():
    x=r[side]
    for level,v in levels.items():
        line([s,v]+[fmt(x[level+'_'+i],x['n']) for i in ('mean','hold','ever')])
add('\n1024 对匹配任务\n')
header(['标准','均成功','仅左','仅右','均失败'])
for key,v in r['pairs_both_left_right_neither'].items():
    assert sum(v)==1024
    line([key,*v])
add('\n分侧误差、首次进入时间和净漂移分位数依次为 P50 / P90 / P95。时间只统计进入者。\n')
header(['侧','位置 mm','朝向 °','首次进入 s','未进入','漂移 mm','漂移 °'])
for side,s in sides.items():
    x=r[side]
    line([s,nums(x['mean_mm']),nums(x['mean_deg']),nums(x['entry_s']),x['miss'],nums(x['drift_mm']),nums(x['drift_deg'])])
add('\n各组单独按初始距离或角度划分。\n')
header(['侧','分组','末秒均值','连续','曾进入'])
for side,s in sides.items():
    x=r[side]
    for group,label in zip(['near','mid','far','small','moderate','large'],['<300 mm','300–800 mm','≥800 mm','<60°','60–150°','≥150°']):
        d=x[group]
        line([s,label]+[fmt(d['basic_'+i],d['n']) for i in ('mean','hold','ever')])
for side,s in list(sides.items())[:2]:
    x=r[side]
    a=x['peak']
    speed=nums([a['v'+str(i)] for i in range(1,7)])
    add(f"\n{s}侧肩至腕峰值速度 {speed} rad/s，超过 1.0001 rad/s 共 {x['speed_exceed_1e-4']} 题。关节越限 {x['limit_violations']} 题，最大越限 {a['limit_excess']:.6g} rad，非活动臂最大偏移 {a['inactive']:.6g} rad，手指最大偏移 {a['finger']:.6g} rad。数值异常 {x['invalid']} 题，增量裁剪 {100*x['clip_fraction']:.3f}%。这些题均纳入分母。")
add('\n使用原生位置驱动和 16/1 求解迭代，关节命令限幅与物理实测速度有差异。自碰撞关闭，未验证轨迹无穿插。')
add('\n同一模型从 HOME 执行，位姿采用本侧基座系 xyz (m) 和 wxyz。')
for side in ('right','left'):
    i=int(side=='left')
    z=np.load(A/(side+'.npz'))
    a=z['traj'][i,-1]
    add(f"\n{side} 请求 {nums(z['goal'][i])}，最终 {nums(a[12:19])}，位置及朝向误差 {nums(a[19:21]*[1000,180/np.pi])} mm / °。")
add('\n测试和录制耗时见 logs/test.log 及 logs/replay.log。')
(A/'report.md').write_text('\n'.join(out)+'\n')
