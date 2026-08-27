import numpy as np
import matplotlib.pyplot as plt
import random

# ================= 系统与算法参数 =================
N_MAX = 8             # 我方最大无人机数量 (最大规模)
M_MAX = 6             # 敌方最大无人机数量 (目标向量维度)
LAMBDA_DECAY = 1.0    # 邻居信任衰减率 (值越大，越快不信任老数据，1.0代表1秒后权重降为0.36)
K_LEAKY = 1.5         # 自身系统遗忘响应率 (控制自身状态更新的敏感度)
NOMINAL_FREQ = 0.1    # 标称计算周期 0.1秒 (10Hz)
JITTER = 0.04         # 随机抖动范围 ±0.04秒 (模拟各系统时钟不同步、CPU负载波动)
DT_SIM = 0.01         # 全局仿真时间步长 (切碎的时间片)

class AsyncDrone:
    def __init__(self, drone_id):
        self.id = drone_id
        self.active = False
        self.U = np.zeros(M_MAX)            # 自身局部输入(决策分配)
        self.X = np.zeros(M_MAX)            # 自身共识估计状态
        
        self.last_compute_time = 0.0        # 上一次计算的物理时间
        self.next_compute_time = 0.0        # 下一次计划唤醒的时间
        self.neighbor_memory = {}           # 邻居记忆库 {id: {"X": vector, "time": timestamp}}

    def activate(self, current_time, target_id=-1):
        """无人机上线/开机"""
        self.active = True
        self.U = np.zeros(M_MAX)
        self.X = np.zeros(M_MAX)
        if 0 <= target_id < M_MAX:
            self.U[target_id] = 1.0
        
        # 初始化定时器
        self.last_compute_time = current_time
        self.next_compute_time = current_time + NOMINAL_FREQ + random.uniform(-JITTER, JITTER)
        self.neighbor_memory.clear()

    def deactivate(self):
        """突然猝死/断电：不通知任何人，不发消息，直接停止工作"""
        self.active = False
        self.U = np.zeros(M_MAX)
        # 注意：这里我们连 X 都没清空，但无所谓，因为它不再发送任何包了

    def change_target(self, target_id):
        """战术转移：修改自身输入向量 U"""
        self.U = np.zeros(M_MAX)
        if 0 <= target_id < M_MAX:
            self.U[target_id] = 1.0

    def receive_msg(self, neighbor_id, neighbor_X, timestamp):
        """异步接收网络消息事件"""
        if not self.active: return
        # 只接收比记忆中更新的时间戳
        if neighbor_id not in self.neighbor_memory or timestamp > self.neighbor_memory[neighbor_id]["time"]:
            self.neighbor_memory[neighbor_id] = {
                "X": neighbor_X.copy(),
                "time": timestamp
            }

    def compute_step(self, current_time):
        """异步本地定时器触发的核心计算逻辑"""
        if not self.active: return

        # 1. 计算时间步长 dt
        dt_loop = current_time - self.last_compute_time
        if dt_loop <= 0: dt_loop = 0.001
        
        # 动态计算自身遗忘因子 alpha
        alpha_dyn = 1.0 - np.exp(-K_LEAKY * dt_loop)

        # 2. 评估邻居信息置信度，计算加权平均
        num_sum = np.zeros(M_MAX)
        den_sum = 0.0
        
        # 自身的状态置信度永远是 1.0 (绝对最新)
        num_sum += 1.0 * self.X
        den_sum += 1.0
        
        # 遍历记忆库中的所有邻居历史状态
        for n_id, memory in self.neighbor_memory.items():
            dt_neighbor = current_time - memory["time"]
            if dt_neighbor < 0: continue
            
            # 核心算法：时间衰减置信度
            confidence = np.exp(-LAMBDA_DECAY * dt_neighbor)
            
            # 自动垃圾回收机制：如果信息太老(比如权重<0.01)，说明节点大概率死了，直接忽略不参与计算
            if confidence > 0.01:
                num_sum += confidence * memory["X"]
                den_sum += confidence

        X_avg = num_sum / den_sum

        # 3. Leaky Consensus 融合自身决策
        self.X = (1.0 - alpha_dyn) * X_avg + alpha_dyn * self.U

        # 4. 更新定时器，调度下一次唤醒
        self.last_compute_time = current_time
        self.next_compute_time = current_time + NOMINAL_FREQ + random.uniform(-JITTER, JITTER)

class SwarmSimulation:
    def __init__(self):
        self.drones =[AsyncDrone(i) for i in range(N_MAX)]

    def get_actual_totals(self):
        """上帝视角：获取真实总分配数"""
        return sum([d.U for d in self.drones if d.active], np.zeros(M_MAX))

    def broadcast_to_neighbors(self, sender_id, current_time):
        """模拟物理层通信：发送带有当前时间戳的 X 向量给当前拓扑邻居"""
        active_ids =[d.id for d in self.drones if d.active]
        if len(active_ids) <= 1: return
        
        idx = active_ids.index(sender_id)
        # 动态环形拓扑：找左边和右边的活邻居
        neighbors = set([
            active_ids[(idx - 1) % len(active_ids)],
            active_ids[(idx + 1) % len(active_ids)]
        ])
        
        for n_id in neighbors:
            # 加入微小的随机传输延迟（模拟网络波动）
            receive_time = current_time + random.uniform(0.0, 0.02)
            # 在仿真里我们直接更新，但时间戳标记为发送的物理时间
            self.drones[n_id].receive_msg(sender_id, self.drones[sender_id].X, current_time)

def run_async_simulation():
    sim = SwarmSimulation()
    total_time = 20.0  # 仿真总时长 20秒
    
    # 记录数据
    history_time = []
    history_actual = []
    history_est_drone2 =[] # 记录一直活着的 Drone 2 的视角
    
    current_time = 0.0
    
    print("[T=0.0s] 仿真开始：无人机出击。目标分配:[敌0: 2架, 敌1: 1架, 敌2: 1架]")
    sim.drones[0].activate(current_time, target_id=0)
    sim.drones[1].activate(current_time, target_id=0)
    sim.drones[2].activate(current_time, target_id=1)
    sim.drones[3].activate(current_time, target_id=2)

    # 细粒度时间片切碎主循环
    while current_time <= total_time:
        
        # ==================== 注入实战事件 ====================
        if abs(current_time - 6.0) < DT_SIM/2:
            print(f"\n[T={current_time:.1f}s] 突发事件：我方无人机 1 突然断联/被击落！(敌0失去目标)")
            sim.drones[1].deactivate()
            
        if abs(current_time - 11.0) < DT_SIM/2:
            print(f"\n[T={current_time:.1f}s] 增援事件：我方无人机 4 开机加入网络，集火敌 0")
            sim.drones[4].activate(current_time, target_id=0)
            
        if abs(current_time - 16.0) < DT_SIM/2:
            print(f"\n[T={current_time:.1f}s] 战术事件：敌3出现！无人机 0 放弃敌0，转火敌3")
            sim.drones[0].change_target(1)

        # ==================== 遍历所有节点：时间片处理 ====================
        for d in sim.drones:
            if d.active and current_time >= d.next_compute_time:
                # 触发本地控制循环计算
                d.compute_step(current_time)
                # 算完立刻向邻居广播自己的新状态
                sim.broadcast_to_neighbors(d.id, current_time)

        # 记录每 0.05 秒的观测数据用于画图
        if round(current_time / DT_SIM) % 5 == 0:
            history_time.append(current_time)
            history_actual.append(sim.get_actual_totals())
            
            # 题设条件：无人机对存活总数 N_alive 有实时准确估计
            N_alive = sum(1 for d in sim.drones if d.active)
            est_total = sim.drones[2].X * N_alive
            history_est_drone2.append(est_total)

        current_time += DT_SIM

    # ==================== 绘图展示 ====================
    history_time = np.array(history_time)
    history_actual = np.array(history_actual)
    history_est_drone2 = np.array(history_est_drone2)
    
    plt.figure(figsize=(14, 8))
    # 为不同的目标分配不同的颜色
    colors = {0: '#E41A1C', 1: '#377EB8', 2: '#4DAF4A', 3: '#984EA3'}
    
    for enemy_id in range(4):
        # 实际地面真值 (虚线)
        plt.plot(history_time, history_actual[:, enemy_id], linestyle='--', 
                 color=colors[enemy_id], alpha=0.5, linewidth=4, 
                 label=f'Target {enemy_id} (Actual Truth)')
                 
        # 无人机2的异步估计值 (实线)
        plt.plot(history_time, history_est_drone2[:, enemy_id], linestyle='-', 
                 color=colors[enemy_id], linewidth=2.5, 
                 label=f'Target {enemy_id} (Est. by Drone 2)')

    # 添加事件参考线
    event_y = 2.8
    plt.axvline(x=6.0, color='k', linestyle=':', alpha=0.7)
    plt.text(6.1, event_y, 'Crash Event: Drone 4 Down', rotation=90, fontsize=10, weight='bold')
    
    plt.axvline(x=11.0, color='k', linestyle=':', alpha=0.7)
    plt.text(11.1, event_y, 'Reinforce: Drone 5,6 Join', rotation=90, fontsize=10, weight='bold')
    
    plt.axvline(x=16.0, color='k', linestyle=':', alpha=0.7)
    plt.text(16.1, event_y, 'Switch: Drone 0,1 -> Target 3', rotation=90, fontsize=10, weight='bold')

    plt.title("Asynchronous Time-decaying Consensus Simulation (Jitter & Random Delays)", fontsize=16, pad=15)
    plt.xlabel("Global Physical Time [s]", fontsize=14)
    plt.ylabel("Number of Assigned Drones", fontsize=14)
    plt.ylim(-0.2, 3.5)
    plt.grid(True, alpha=0.3, linestyle='-.')
    
    # 调整图例
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper right', ncol=2, fontsize=10)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_async_simulation()