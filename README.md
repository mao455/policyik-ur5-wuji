# PolicyIK · UR5 + Wuji

## 高尔夫球抓取与四球实验

- [P4 配对实验与 Task 27 全局实测](p4/REPORT.md) · [P3 与四球高尔夫抓取对照](p4/golf_grasp_comparison.md)
- [P3 手臂服务与手型](p3/service.py) · [P4 闭环控制](p4/control.py) · [进场规划](p4/planner.py) · [闭合判断](p4/gate.py) · [Bench 四球控制器](https://github.com/mao455/bench/tree/main/research/work/golf27/B/rep1/mesh_cartesian_v2)

公开源码包含 P1、P2 中用到的运动学、保护和 RGB 定位模块。运行 P3、P4 需要本地准备机器人资产、标定、相机参数和权重。报告中的离线复核还需要归档记录。

## 共享到位控制器
在仓库根目录运行以下命令。查看[实验报告](artifacts/report.md)和[左右臂推理示例](artifacts/examples.sh)。公开仓库仅提供项目代码、配置、许可证和文档。训练池、机器人资产、模型权重、原始轨迹、日志、图表和视频需要在本地准备或生成。

使用 ../bench/.envs/sim/bin/python 只读复用 Python 3.11.15、Torch 2.7 cu128、Isaac Sim 5.1.0、Isaac Lab v2.3.2 (37ddf626871758333d6ed89cf64ad702aef127d0)、rl_games 1.6.1。版本见 requirements.txt，环境入口可设置 IK_PY。py 追加 ../bench/data/IsaacLab/source 的 RL 等模块。IK_ASSET 默认 ../bench/data/dex2bench_dataset/Robots_p/ur5+wuji。资产哈希见 data/assets.sha256。硬件见 logs/gpu.txt。

以下是实跑流程。复跑训练请在新项目副本执行，避免覆盖已有日志、模型或测试结果。样本池由 prepare.py 生成，原生绝对关节和目标分别为六、七维。split.npz 保存统一构型和分区，manifest.json 保存哈希。最低高度和稀疏包络仅作粗筛。data/stats.json 按右、左排序，分位依次为 0、5、50、90、95、100%。训练距离分布取循环移位示例配对，运行时独立随机抽取不同起点、目标。验证和测试固定前半起点配后半目标，每对按右、左交错。

```bash
mkdir -p logs data artifacts
./py prepare.py
./py tests.py
./py run.py check --n 128
./py run.py baseline --n 512
./train.sh 4096 500 > logs/tr500.log 2>&1
./py stage.py early
./py stage.py middle
./py stage.py late
./py stage.py freeze
./py examples.py
./py plot.py
./py replay.py
```

第 201 至 300 轮同步 CUDA 计时并输出 logs/benchmark.json。每 100 轮保存 ckptK.pth 和 actorK.pt。单独恢复及验证示例如下。恢复时从回合边界重新采样，恢复网络、归一化、优化器、当前学习率、随机数和课程步，无法保证逐位重放。各段末端为完整回合边界。训练日记 logs/train.jsonl 每十轮采样，前 500 轮 err 恰逢复位，之后改记复位前误差。验收全部使用冻结轨迹。可用 ./py spot.py 加轮数补做现有权重的验证，冻结前以实际 validation.csv 为准。

```bash
./train.sh 4096 1500 --resume artifacts/ckpt500.pth
./train.sh 4096 3500 --resume artifacts/ckpt1500.pth
./py run.py val --n 512 --model artifacts/actor1500.pt
./py -m policyik_sim.metrics val1500
```

best.pt 含模型状态、输入及价值统计、机器人链、限位、TCP、频率、关节顺序和切片。controller.Controller().reset(side,q0,goal) 后每 0.05 s 对同一实例调用 step(side,q,dq,goal)。输入本侧基座下的 xyz 与单位 wxyz，返回本侧六维绝对目标。左右记忆独立，每侧同时仅一个实例状态。core.local 用同一世界系基座与掌姿做相对变换，自动消除环境偏移。单条 HOME 推理示例见下方，--n 2 维持配对布局，另一环境保持 HOME 目标。

上游依据为 arXiv 2611.05372 第 3、4、5.1 节和附录 A、B，PolicyIK 5df1a776814023b56cd4bf18db1e3da72338810c 和 enactic/openarm_isaac_lab bad82e23716e6941c2de78ccb978f57c78b37734。git diff eaa8e43 -- policyik_sim 可查看适配。Bench2Dex 本地 ef3bbc61446d3bcd0694ab66641a5e992e59031a 的机器人、补偿和 27 号 YAML 与 cb534c1f297d3f10c4e2c9573af3af4aae9243a1 逐字节相同。保留 LICENSE 和 LICENSE.Bench2Dex。读取场景仅核对来源。场景去掉台面和物体，原安装 yaw 保留，使用每环境 Robot 根路径，未调用接触材料后处理。USD 的部分空辅助链接 visuals 引用有警告，未更改源资产。物理读回和 FK 见 logs/check3.log。

训练和评估分别注册 PolicyIK-UR5-Wuji-v0 和 PolicyIK-UR5-Wuji-Eval-v0。使用 ManagerBasedRLEnv、rl_games 原训练循环和上游 YAML，保留 11 个奖励及时间缩放，4501 控制步切换代价。以本侧掌链接计算实际奖励，6 轴累计参考原生限幅。统一编码切片为 q 0–5、dq 6–11、目标位置 12–14、三点 15–23、粗位置/旋转 24–29、细位置/旋转 30–35、历史 36–37、参考差 38–43、前一动作 44–49。每轮按侧分别打乱、交错合并，五次更新遍历相同分片。训练使用关节观测噪声 ±0.01。没有切换目标、在线 IK、重试、修正或模型平均。与论文机器人、频率和分布不同。

轨迹 npz 中 traj 列依次为 q(6)、dq(6)、掌姿(7)、误差(m,rad)、命令(6)、动作(6)。每题记录执行后 107 拍，末 20 拍计算均值和连续率。漂移为第 87 到 107 拍的净位移和转角。逐题 CSV 位置 mm、角度 °、时间 s、关节 rad、速度 rad/s。diag 取每个物理子步峰值。视频用真实轨迹驱动 URDF 碰撞网格凸包，静止臂和手指显示名义姿态，掌姿和误差来自仿真读数。


```bash
./py run.py infer --n 2 --side right --goal 0.307254374 -0.365483105 0.769332111 0.656531572 -0.344625086 0.473841906 -0.475051224
./py run.py infer --n 2 --side left --goal 0.307142764 0.364750266 0.771260202 0.656909704 0.344247639 0.474116206 0.474528253
./py run.py verify --n 512 --model artifacts/best.pt
./py controller.py artifacts/best.pt artifacts/val3400.npz
./py report.py
```

本轮验证另含 600、700、800、900、1100、1200、1300、1400 轮的冻结副本。复现实验时在 stage.py freeze 之前用 ./py spot.py 600 700 800 900 1100 1200 1300 1400 补齐。最终训练阶段在达到样本上限后结束。按 512 环境分四批完成单次测试，所有帧均取执行后测量值。测试已结束，直接查看 artifacts/report.md 或运行 ./py -m policyik_sim.metrics test 可从轨迹重算。test0_*.mp4 为右侧，test1_*.mp4 为左侧。

冻结版的 GPU 同观测动作最大差为 0，逐拍同步上一状态并用 FK 时命令误差 P95 为 1.05e-5 rad，最大 1.35e-4 rad。FK 独立闭环验证的均值成功数左、右各 236，连续成功左 231、右 230，链接版分别为 235、237 和 231、232。无反馈地将另一控制器的实测历史强行回放给持续累积命令的控制器会产生很大偏差，实测最高 2.24 rad。部署时必须用执行本控制器命令后得到的反馈。logs/parity.log 和 logs/verify3400.log 保留对照。

测试失败集中于大角度和远距离。两侧各 145 题未持续保持，其中 92 题从未进入，53 题曾进入。若继续研究，建议先固定模型和验证题，仅延长评估窗口检验剩余失败中有多少属于到位过晚。
