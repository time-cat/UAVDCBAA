# A Probabilistic Flow Framework for Decentralized Cooperative Active Area Defense

本仓库是论文 **A Probabilistic Flow Framework for Decentralized Cooperative Active Area Defense in Swarm-on-Swarm Interceptions** 的配套代码、实验数据、模型文件、绘图脚本和结果文件。

论文作者：Tong Jiang, Xuechen Gu, Jianchuan Ye, Zengzhen Mi and Tao Jiang

论文状态：accepted manuscript，接受日期为 **2026-07-14**

论文文件：[drones-4401407-done_re.pdf](drones-4401407-done_re.pdf)

![Pursuit-evasion visualization](pursuit_evasion.gif)

> 本项目面向无人机集群协同拦截、目标分配和主动区域防御的学术研究。仓库中的实现以仿真和算法验证为主，不代表可直接部署到真实飞行器或真实安防系统。

## 项目简介

在面向机场、电力设施、体育场馆和灾害应急空域等民用场景的主动区域防御任务中，防御无人机需要在有限通信、有限探测和受限飞行动力学条件下，协同拦截来袭无人机集群。

传统的静态目标分配方法通常只考虑“哪架防御机距离哪架入侵机更近”，难以描述以下因素：

- 拦截成功率会受到入侵机到保护中心的距离影响；
- 防御机与入侵机之间的相对距离并不等价于真实的可拦截性；
- 迎头、侧向和追尾等不同交战几何会产生显著不同的成功率；
- 物理拦截具有一次性消耗特征，成功拦截后防御资源会减少；
- 多架防御机重复分配到同一目标时存在边际收益递减；
- 成功拦截后的剩余防御资源可能需要继续转移到其他目标；
- 分布式节点只能看到局部态势，通信还可能存在范围限制和延迟。

本项目实现了一个将飞行动力学、闭环轨迹跟踪、拦截概率学习、概率消耗流和分布式目标分配结合起来的仿真框架。论文中的核心方法称为 **Distributed Flow-regularized Market-based Consensus (DFMC)**；当前代码中对应的主要决策器类名为 `DDFODecisionMaker`，部分早期实验脚本中还保留了 `MDAC`、`CBAA`、`HCDFO` 和 ADMM 等历史命名。

## 核心方法

### 1. 气动感知的固定翼无人机模型

每架 UAV 使用六维状态：

```text
[x, y, z, v, theta, psi]
```

其中：

- `x, y, z`：ENU 惯性坐标系下的位置；
- `v`：空速；
- `theta`：航迹角或俯仰相关角度；
- `psi`：航向角。

模型考虑纵向加速度、重力和阻力项，并对控制输入施加速度和角速度约束。相关实现位于：

- `uav_model_6.py`
- `pid_controller_6.py`
- `maneuver_a.py`
- `maneuver_d.py`

### 2. 双闭环轨迹跟踪

轨迹跟踪采用级联控制结构：

1. 外环根据位置误差生成期望速度向量；
2. 将期望速度映射为空速、航迹角和航向角参考值；
3. 内环分别跟踪速度、航迹角和航向角；
4. 在纵向通道中使用反馈线性化补偿重力和气动阻力；
5. 使用物理约束对控制指令进行饱和。

### 3. 拦截概率先验

对防御机 `i` 和入侵机 `j`，项目使用三个几何特征估计拦截成功概率：

```text
d_js   入侵机到地面站或保护中心的距离
d_ij   防御机到入侵机的距离
tau_ij  入侵机视角下的防御机-保护中心夹角
```

论文中使用闭环飞行动力学仿真采集单对单拦截数据，再使用带标准化的 KNN 回归器学习：

```text
p_ij = P(success | d_js, d_ij, tau_ij)
```

在线运行时，训练好的模型被离线编译为规则三维查找表，并通过三线性插值快速查询。相关文件和脚本为：

- `generate_prior.py`：生成单对单轨迹样本并训练 KNN 模型；
- `intercept_model.pkl`：训练好的 KNN Pipeline；
- `simple_knn.py`：将模型编译为规则网格查找表；
- `intercept_lookup.pkl`：运行时使用的查找表；
- `plot/visual_intercept_model.py`：绘制模型预测面；
- `plot/plot_interceptdata.py`：绘制拦截性能分析图。

### 4. 概率消耗流

多个防御机共同分配到同一目标 `j` 时，集体拦截成功率采用联合概率：

```text
p_j = 1 - product_i (1 - p_ij) ^ m_ij
```

其中 `m_ij` 表示防御机 `i` 是否初始分配给目标 `j`。

由于防御机是一次性物理拦截资源，项目进一步计算每架防御机在该目标上的期望消耗 `c_ij`，并将剩余概率流分配到后续目标。二次转移流通过带二次正则项的水位填充投影求解：

```text
min <B_i, N_i> + gamma / 2 * ||N_i||_F^2
subject to:
    sum_k n_ijk = 1 - c_ij
    0 <= n_ijk <= 1
```

这使得目标分配不仅关注当前目标的直接代价，也会考虑拦截后剩余资源的空间转移代价。

### 5. 分布式市场共识

防御机维护带时间戳的局部态势表，并通过邻域通信融合友军和入侵机信息。局部决策包括：

- 根据局部态势估计当前目标负载；
- 计算目标进入阈值和负载惩罚；
- 估计自身对各目标的拦截成功率；
- 对每个候选目标求解二次转移流；
- 在直接拦截和待命轨道之间选择局部代价最小的动作；
- 定期向通信邻居广播更新后的态势和决策信息。

## 论文中的主要结论

以下数字来自仓库中的论文 PDF，表示论文报告的实验结果，不应直接理解为当前源码在任意环境下运行所得的固定结果。

| 方法 | 平均拦截入侵机数量 | 平均每智能体每决策周期计算时间 |
| --- | ---: | ---: |
| DCBAA | `9.762 +/- 1.137` | `4.109 +/- 0.134 ms` |
| MTCBAA | `10.254 +/- 1.208` | `4.514 +/- 0.109 ms` |
| DFMC（本文方法） | `10.698 +/- 1.190` | `4.967 +/- 0.173 ms` |

论文还报告了以下趋势：

- 多架防御机分配到同一目标时，目标的联合拦截概率逐渐饱和；
- 随着共同分配的防御机数量增加，单架防御机的期望消耗下降；
- 剩余流和二次转移代价上升，从而抑制对单个目标的过度集中；
- 在防御机和入侵机规模同步增加时，DFMC 的拦截率保持相对稳定；
- 论文设置中，仿真步频率为 `10 Hz`，决策频率为 `2 Hz`。

## 目录结构

```text
.
├── drones-4401407-done_re.pdf     # 已接受论文稿件
├── agents.py                      # UAV、地面站、态势表和通信实体
├── simulate.py                    # 主仿真引擎和默认 18-vs-18 场景
├── decision_maker.py              # 随机、贪心、CBAA 和 DDFO/DFMC 决策器
├── uav_model_6.py                 # 固定翼 UAV 动力学模型
├── pid_controller_6.py            # 级联 PID 和轨迹跟踪控制器
├── maneuver_a.py                 # 入侵机机动动作
├── maneuver_d.py                 # 防御机机动动作
├── generate_prior.py              # 生成拦截概率训练样本和 KNN 模型
├── simple_knn.py                  # 生成在线查找表
├── optimize_ddfo.py               # 使用 Optuna 优化 DDFO 超参数
├── ddfo_opt.db                   # 已保存的 Optuna 优化数据库
├── intercept_model.pkl            # KNN 拦截概率模型
├── intercept_lookup.pkl           # 运行时三维拦截概率查找表
├── simulation_data_*.pkl          # 仿真轨迹和事件日志
├── decider/
│   ├── decider_test.py            # 简化二维分布式分配实验
│   ├── MDAC.py                    # 分布式决策实验组件
│   └── admm1.py                   # ADMM/共识实验组件
├── experiment/
│   ├── test_ni.py                 # 概率消耗流和转移代价验证
│   ├── build_solve.py             # 水位填充和分配求解器实验
│   ├── cbaa_dual.py               # CBAA、对偶分解和拍卖算法对比
│   ├── test_aldac.py              # 异步共识实验
│   ├── test_ldac.py               # LDAC 类实验
│   ├── test_distable.py           # 态势稳定性实验
│   └── ac_plot.py                 # 二维统计图表生成
└── plot/
    ├── plot_3dtraj_succ.py        # 成功拦截轨迹图
    ├── plot_3dtraj_fail.py        # 失败拦截轨迹图
    ├── visual_intercept_model.py  # 拦截概率模型可视化
    ├── visual_sim.py              # 轨迹动画
    ├── visual_sim_net.py          # 轨迹和网络拓扑动画
    ├── compare_example.py         # 不同算法场景对比图
    ├── evo_result*.py              # 演化/多智能体结果图
    ├── formation_config.py         # 编队初始化图
    ├── problem.py                 # 概率流问题示意图
    └── plane*.stl                 # 3D UAV 模型
```

## 环境要求

论文实验环境为：

- Ubuntu 22.04
- Python 3.10.13
- ROS 2 Humble
- Intel i9-13900HX
- 32 GB RAM

当前仓库中的主要脚本是独立 Python 脚本。可见源码不依赖 `rclpy`，因此运行这些脚本时通常不需要启动 ROS 2；如果要复现实验论文中描述的节点化部署方式，则仍建议使用论文中的 ROS 2 Humble 环境。

建议使用 Python 3.10 或 3.11 创建虚拟环境：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 核心依赖

```bash
python -m pip install numpy scipy matplotlib pandas scikit-learn
```

### 可选依赖

以下依赖只在对应功能中使用：

```bash
# 3D STL、网络拓扑和高级可视化
python -m pip install numpy-stl networkx pyvista open3d

# 超参数搜索和 Optuna Dashboard
python -m pip install optuna optuna-dashboard
```

说明：

- `numpy`、`scipy`、`matplotlib`、`scikit-learn` 用于核心仿真、概率模型和大部分绘图；
- `pandas` 主要用于部分成功率数据解析；
- `numpy-stl` 对应源码中的 `from stl import mesh`；
- `pyvista` 和 `open3d` 只在高级 3D 渲染或 STL 简化脚本中需要；
- `optuna` 只在运行 `optimize_ddfo.py` 时需要；
- 当前仓库没有 `requirements.txt` 或 `pyproject.toml`，安装依赖时请根据实际实验脚本选择。

## 快速开始

### 1. 运行默认物理仿真

在仓库根目录执行：

```bash
python simulate.py
```

默认场景包含：

- 18 架入侵机；
- 18 架防御机；
- 入侵机采用一字队形；
- 防御机采用环形部署；
- 仿真步长为 `0.1 s`；
- 默认仿真时长为 `100 s`；
- 输出文件为 `simulation_data.pkl`。

输出日志是一个 Python pickle 字典，主要字段包括：

```python
{
    "config": {...},
    "metadata": {...},
    "time": [...],
    "ground_station": [...],
    "events": [...],
    "attackers": {...},
    "defenders": {...},
}
```

其中 `events` 记录 `INTERCEPTION` 和 `TARGET_DESTROYED` 等事件，`attackers` 和 `defenders` 保存每个时间步的状态。

可以通过环境变量改变输出文件名：

```bash
SIM_SAVE_PATH=simulation_data_custom.pkl python simulate.py
```

Windows PowerShell：

```powershell
$env:SIM_SAVE_PATH = "simulation_data_custom.pkl"
python simulate.py
Remove-Item Env:SIM_SAVE_PATH
```

### 2. 生成仿真动画

`plot/visual_sim.py` 默认读取根目录下的 `simulation_data.pkl`：

```bash
python plot/visual_sim.py
```

默认输出：

```text
uav_engagement.gif
```

网络拓扑动画脚本使用带有特定结构的中间数据文件，默认文件名为 `simulation_data_4_1.pkl`：

```bash
python plot/visual_sim_net.py
```

如果该文件不存在，请先准备相应的算法对比数据，或修改脚本顶部的输入文件名。

### 3. 绘制成功和失败的单机拦截轨迹

仓库已提供对应的中间数据：

```bash
python plot/plot_3dtraj_succ.py
python plot/plot_3dtraj_fail.py
```

默认读取：

- `simulation_data_succ.pkl`
- `simulation_data_fail.pkl`

默认输出：

- `3d_traj_succ.pdf`
- `3d_traj_fail.pdf`

### 4. 验证概率流和二次转移代价

```bash
python experiment/test_ni.py
```

该脚本固定单架防御机的个体成功率，并改变共同分配到单个目标的防御机数量，输出：

- 联合拦截概率；
- 单架防御机的期望消耗；
- 剩余转移流；
- 水位填充求解得到的二次转移代价。

默认输出：

```text
transition_cost.pdf
```

该实验对应论文中的边际拦截效果和转移代价验证。

### 5. 运行二维分配和共识实验

```bash
python decider/decider_test.py
```

该脚本包含随机分配、局部贪心、CBAA 和分布式 ADMM/共识实验。默认配置位于 `decider/decider_test.py` 的 `Config` 类中：

```python
Config.NUM_BLUE = 15
Config.NUM_RED = 15
Config.GAMMA = 3.0
Config.MAX_TIME_STEPS = 20
```

如果只需要导入实验环境和求解器，可以使用：

```python
from decider.decider_test import (
    Config,
    InterceptionEnv,
    run_cbaa_simulation,
    run_distributed_simulation,
    solve_greedy_assignment,
)
```

### 6. 查看拦截概率模型

```bash
python plot/visual_intercept_model.py
```

该脚本读取 `intercept_model.pkl`，并绘制：

- 成功/失败样本的距离分布；
- 拦截角度分布；
- 经验成功率；
- 不同交战角度下的模型预测面。

## 切换决策算法

在 `agents.py` 中，`DefenderUAV` 支持以下算法名称：

| `algo_type` | 决策器 | 说明 |
| --- | --- | --- |
| `random` | `RandomDecisionMaker` | 随机目标分配 |
| `greedy` | `GreedyDecisionMaker` | 只按当前距离进行局部贪心 |
| `cbaa` | `CBAADecisionMaker` | 基于友方态势表的拍卖式分配 |
| `ddfo` | `DDFODecisionMaker` | 使用拦截概率先验和概率流的分布式决策器，对应论文中的 DFMC 主线实现 |

默认的 `simulate.py` 使用：

```python
DefenderUAV(cfg)
```

这等价于 `algo_type="cbaa"`。如果要测试代码中的概率流决策器，可将场景初始化中的防御机创建方式改为：

```python
DefenderUAV(cfg, algo_type="ddfo")
```

运行 `ddfo` 时，根目录下必须存在：

```text
intercept_lookup.pkl
```

该文件由 `DDFODecisionMaker` 通过 `InterceptProbEstimator` 加载。

## 生成拦截概率模型

运行时使用的模型文件已经包含在仓库中，一般不需要重新训练。完整的数据生成思路如下：

1. 使用强制 1v1 匹配运行单对单闭环飞行仿真；
2. 记录防御机和入侵机的相对几何状态；
3. 以“是否在入侵机到达目标前被拦截”为标签；
4. 使用 `StandardScaler + KNeighborsRegressor` 训练概率估计器；
5. 将 KNN 模型离线编译成 `50 x 50 x 20` 的三维查找表。

对应脚本：

```bash
python generate_prior.py
python simple_knn.py
```

注意：当前快照中的 `generate_prior.py` 属于研究过程脚本，`Forced1v1DecisionMaker` 的构造函数与现有 `BaseDecisionMaker` 接口存在兼容性问题，重新采集数据前可能需要先调整该脚本中的构造函数调用。仓库中已经提供 `intercept_model.pkl` 和 `intercept_lookup.pkl`，因此不影响直接运行已保存模型的推理和绘图流程。

## 超参数优化

`optimize_ddfo.py` 使用 Optuna 对 DDFO 决策器的部分参数进行搜索，并通过环境变量将参数传递给仿真进程：

```bash
python optimize_ddfo.py
```

优化过程保存在：

```text
ddfo_opt.db
```

可选地使用 Dashboard 查看：

```bash
optuna-dashboard sqlite:///ddfo_opt.db
```

该脚本默认进行大量试验，并且每个 trial 会重复运行仿真。运行前请根据计算资源修改：

- `EVALS_PER_TRIAL`
- `n_trials`
- `n_jobs`
- 仿真超时时间

如果只想向单次仿真传入参数，可使用 JSON 环境变量：

```bash
DDFO_OPT_PARAMS='{"lambda_a1": 2.0, "lambda_b1": 0.2, "lambda_lf": 10.0, "gamma": 0.1, "by_b": 30.0}' \
python simulate.py
```

Windows PowerShell：

```powershell
$env:DDFO_OPT_PARAMS = '{"lambda_a1":2.0,"lambda_b1":0.2,"lambda_lf":10.0,"gamma":0.1,"by_b":30.0}'
python simulate.py
Remove-Item Env:DDFO_OPT_PARAMS
```

## 已提供的实验结果与可视化文件

| 文件 | 内容 |
| --- | --- |
| `drones-4401407-done_re.pdf` | 论文 accepted manuscript |
| `3d_traj_succ.pdf` | 成功单机拦截的三维轨迹、姿态和距离变化 |
| `3d_traj_fail.pdf` | 失败单机拦截的三维轨迹、姿态和距离变化 |
| `transition_cost.pdf` | 联合拦截概率、个体消耗、剩余流和转移代价 |
| `intercept_performance.pdf` | 单机拦截性能分析 |
| `model_predictions.pdf` | KNN 拦截概率预测面 |
| `algorithm_comparison.pdf` | 多种分配策略的场景对比 |
| `evo_result.pdf` | 多智能体演化/网络拓扑结果 |
| `pursuit_evasion.gif` | 单追逐者-逃逸者动画 |
| `uav_engagement.gif` | 多 UAV 交战动画 |
| `simulation_data_succ.pkl` | 成功拦截轨迹数据 |
| `simulation_data_fail.pkl` | 失败拦截轨迹数据 |
| `simulation_data_18_18.pkl` | 18-vs-18 场景数据 |
| `intercept_model.pkl` | KNN 拦截概率模型 |
| `intercept_lookup.pkl` | 三维运行时查找表 |
| `ddfo_opt.db` | Optuna 超参数优化记录 |

部分绘图脚本还保留了对研究过程中间文件的引用，例如 `simulation_data_1_1.pkl`、`simulation_data_2.pkl`、`simulation_data_3_1.pkl` 和 `simulation_data_4_1.pkl`。这些文件不一定包含在当前快照中，因此运行对应脚本前需要准备数据或修改输入路径。

## 当前源码默认参数与论文参数的差异

论文最终实验配置和当前仓库中的默认脚本并不完全一致。下面列出几个重要差异：

| 参数 | 论文实验配置 | 当前 `simulate.py` 默认值 |
| --- | ---: | ---: |
| 仿真时长 | `250 s` | `100 s` |
| 仿真步长 | `0.1 s` | `0.1 s` |
| 决策频率 | `2.0 Hz` | `2.0 Hz` |
| 默认规模 | 论文中包含多种规模 | 18 attackers vs 18 defenders |
| 保护区域半径 | `2.5 km` | `2500 m` |
| GCS 位置 | `[0, 0, 0]`（论文记号） | `[0, 0, 120] m` |
| 拦截半径 | `10 m`（论文表格） | `150 m`（当前脚本） |
| 默认防御决策器 | DFMC | `cbaa` |

因此：

- `python simulate.py` 是一个可运行的公开示例场景；
- 它不保证直接生成论文表格中的完全相同数值；
- 若要严格复现实验，应以论文第四节的配置为准，并统一脚本中的仿真时长、拦截半径、场景初始化、随机种子和算法实现；
- 仓库中已经提供了论文对应的主要结果图和中间数据，建议优先使用这些文件检查论文结果。

## 随机性与可复现性

项目中的多个脚本使用 `numpy.random` 或 Python `random`，部分默认流程没有固定随机种子。因此重复运行可能得到不同轨迹和性能结果。

为了进行可复现实验，建议：

1. 在场景生成前同时设置 NumPy 和 Python 的随机种子；
2. 记录所有仿真参数和算法超参数；
3. 记录 Python、NumPy、SciPy、scikit-learn 和 Matplotlib 版本；
4. 保存输入场景、随机种子和输出 pickle；
5. 不要覆盖仓库中已经提供的结果文件，使用新的输出文件名；
6. 对多次随机试验报告均值和标准差，而不是只报告单次结果。

## 数据和安全说明

仓库中的 `.pkl` 文件由 Python `pickle` 序列化生成。`pickle` 在加载时可能执行任意代码，因此：

- 只加载可信来源的模型和数据文件；
- 不要直接加载来源不明的 `.pkl` 文件；
- 如果要在生产环境或公共服务中使用模型，应转换为经过验证的安全数据格式；
- 公开发布前建议对数据文件做哈希校验，并在 release 中注明文件版本。

## 局限性

当前实现主要用于学术仿真，存在以下限制：

- 多机拦截事件的独立性假设不能完全描述共同机动、共享感知误差和气动耦合；
- 当前运动模型和控制器仍是简化模型，不能替代真实飞控、避障和通信栈；
- KNN 概率先验依赖训练数据覆盖范围，超出训练分布时的外推结果需要谨慎解释；
- 仿真中的通信和态势融合是软件层面的抽象，不等价于真实无线链路；
- 当前代码没有硬件在环、实机飞行或真实传感器验证；
- 论文讨论的适用对象主要是低空、低至中等速度的旋翼或轻型固定翼无人机，不适用于高速巡航导弹、弹道目标等超出 UAV 动力学能力边界的目标；
- 当前仓库包含研究过程脚本和历史实验脚本，文件命名与论文最终算法命名并不完全统一。

## 责任使用声明

本项目仅用于：

- 民用关键基础设施保护研究；
- 未授权无人机入侵的仿真分析；
- 多无人机协同、分布式优化和控制算法研究；
- 算法可解释性、性能评估和教育用途。

使用者应遵守适用的法律法规、空域管理要求、数据保护要求和负责任创新原则。未经充分安全验证，不应将本项目直接用于真实世界的自动拦截、攻击或其他可能造成人身伤害、财产损失和公共安全风险的系统。

## 许可证

当前仓库快照中没有 `LICENSE` 文件，因此代码许可证尚未被正式声明。README 本身不会自动授予代码使用、修改、再发布或商业使用权。

正式开源前建议：

1. 为代码选择并添加明确的开源许可证，例如 MIT、BSD-3-Clause 或 Apache-2.0；
2. 明确论文、代码、预训练模型、仿真数据和 3D 模型是否采用相同许可证；
3. 论文 PDF 中声明的 CC BY 许可不应自动推定为仓库中所有代码和数据的许可证；
4. 在 `LICENSE`、论文引用信息和 release 说明中保持一致。

## 引用

如果本项目或其中的代码、模型、数据和图表对你的研究有帮助，请引用随仓库提供的论文：

```bibtex
@article{jiang2026probabilistic,
  title   = {A Probabilistic Flow Framework for Decentralized Cooperative
             Active Area Defense in Swarm-on-Swarm Interceptions},
  author  = {Jiang, Tong and Gu, Xuechen and Ye, Jianchuan and
             Mi, Zengzhen and Jiang, Tao},
  journal = {Drones},
  year    = {2026},
  note    = {Accepted manuscript included in this repository}
}
```

如需正式发表版本的卷期、页码或 DOI，请以作者提供的最终出版信息为准。

## 联系方式

论文作者、单位和通讯作者信息请参阅 [drones-4401407-done_re.pdf](drones-4401407-done_re.pdf) 首页。Bug、复现实验问题和改进建议建议通过 GitHub Issues 提交，并同时提供：

- 操作系统；
- Python 版本；
- 依赖版本；
- 使用的脚本和命令；
- 完整错误信息；
- 随机种子和配置参数；
- 可公开的最小复现数据。
