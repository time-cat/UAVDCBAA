import numpy as np
import matplotlib.pyplot as plt
import random

# ================= 系统参数 =================
N_MAX = 8             # 我方最大规模
M_MAX = 6             # 敌方最大规模
TIMEOUT = 2.0         # 超时阈值
NOMINAL_FREQ = 0.1    
DT_SIM = 0.01         

class DroneWithTable:
    def __init__(self, drone_id):
        self.id = drone_id
        self.active = False
        self.table_target = np.full(N_MAX, -1, dtype=int)
        self.table_ts = np.zeros(N_MAX)
        self.next_comm_time = 0.0

    def activate(self, current_time, target_id):
        self.active = True
        self.update_self(current_time, target_id)
        self.next_comm_time = current_time + NOMINAL_FREQ + random.uniform(-0.02, 0.02)

    def update_self(self, current_time, target_id):
        if self.active:
            self.table_target[self.id] = target_id
            self.table_ts[self.id] = current_time

    def receive_table(self, incoming_target, incoming_ts):
        if not self.active: return
        for i in range(N_MAX):
            if incoming_ts[i] > self.table_ts[i]:
                self.table_target[i] = incoming_target[i]
                self.table_ts[i] = incoming_ts[i]

    def get_estimates(self, current_time):
        counts = np.zeros(M_MAX)
        for i in range(N_MAX):
            if (current_time - self.table_ts[i]) < TIMEOUT:
                tid = self.table_target[i]
                if tid != -1: counts[tid] += 1
        return counts

def run_clear_simulation():
    drones = [DroneWithTable(i) for i in range(N_MAX)]
    current_time = 0.0
    total_time = 22.0
    
    res = {"time": [], "actual": [], "est": []}

    # 初始分配
    drones[0].activate(0, 0); drones[1].activate(0, 0)
    drones[2].activate(0, 1); drones[3].activate(0, 1)
    drones[4].activate(0, 2)

    while current_time <= total_time:
        # 事件注入
        if abs(current_time - 6.0) < DT_SIM/2: drones[4].active = False
        if abs(current_time - 11.0) < DT_SIM/2:
            drones[5].activate(current_time, 2); drones[6].activate(current_time, 2)
        if abs(current_time - 16.0) < DT_SIM/2:
            drones[0].update_self(current_time, 3); drones[1].update_self(current_time, 3)

        # --- 异步环状通信模拟 (修改部分) ---
        active_drones = [d for d in drones if d.active]
        active_ids = [d.id for d in active_drones]
        
        for d in drones:
            if d.active and current_time >= d.next_comm_time:
                # 1. 刷新自己的信息
                d.update_self(current_time, d.table_target[d.id])
                
                # 2. 寻找环状拓扑中的邻居
                if len(active_ids) > 1:
                    # 找到自己在活跃列表中的位置
                    my_idx = active_ids.index(d.id)
                    # 计算左邻右舍的 ID (取模实现环状)
                    left_neighbor_id = active_ids[(my_idx - 1) % len(active_ids)]
                    right_neighbor_id = active_ids[(my_idx + 1) % len(active_ids)]
                    
                    # 3. 只发送给这两个邻居
                    neighbors = {left_neighbor_id, right_neighbor_id}
                    for n_id in neighbors:
                        # 模拟网络传输：邻居接收到我的表
                        drones[n_id].receive_table(d.table_target, d.table_ts)
                
                # 重置下一次通信时间
                d.next_comm_time = current_time + NOMINAL_FREQ + random.uniform(-0.02, 0.02)

        # 记录数据
        if round(current_time/DT_SIM) % 5 == 0:
            res["time"].append(current_time)
            actual = np.zeros(M_MAX)
            for d in drones:
                if d.active: actual[d.table_target[d.id]] += 1
            res["actual"].append(actual)
            res["est"].append(drones[2].get_estimates(current_time))

        current_time += DT_SIM

    # ==================== 改进的可视化部分 ====================
    time_arr = np.array(res["time"])
    actual_arr = np.array(res["actual"])
    est_arr = np.array(res["est"])

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    target_names = ["Enemy 0 (Alpha)", "Enemy 1 (Beta)", "Enemy 2 (Gamma)", "Enemy 3 (Delta)"]
    colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:purple']

    for i in range(4):
        ax = axes[i]
        # 绘制真实值 - 使用粗浅色背景线
        ax.step(time_arr, actual_arr[:, i], where='post', color=colors[i], 
                alpha=0.3, linewidth=5, label=f'Actual Truth')
        
        # 绘制估计值 - 使用细深色实线
        ax.plot(time_arr, est_arr[:, i], color=colors[i], 
                linewidth=1.5, label=f'Swarm Estimate')
        
        ax.set_ylabel("Count")
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks([0, 1, 2, 3])
        ax.grid(axis='y', alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title(target_names[i], fontsize=10, loc='left', pad=-15)

        # 标注关键事件线
        for event_t, event_txt in zip([6.0, 11.0, 16.0], ["Drone 4 Down", "5,6 Join", "0,1 Switch"]):
            ax.axvline(x=event_t, color='gray', linestyle='--', alpha=0.5)
            if i == 0: ax.text(event_t, 3.2, event_txt, ha='center', fontsize=8)

    axes[-1].set_xlabel("Time (seconds)")
    plt.suptitle("Distributed State Table Consensus: Tracking Multi-Target Assignments", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

run_clear_simulation()