import numpy as np
import matplotlib.pyplot as plt

# ================= 系统参数 =================
N_MAX = 8       # 我方最大无人机数量 (8维我方上限)
M_MAX = 6       # 敌方最大无人机数量 (6维敌方共识向量)
ALPHA_MAX = 0.16  # 突发事件时的响应速度
ALPHA_MIN = 0.05  # 稳态时的平滑参数
ALPHA_DECAY = 0.01 # 每步衰减量

# 梯度触发阈值：如果 X 的变化量超过这个值，认为发生了异动
GRADIENT_CHANGE_THRESHOLD = 0.05
class Drone:
    def __init__(self, drone_id):
        self.id = drone_id
        self.active = False         # 存活状态
        self.U = np.zeros(M_MAX)    # 局部输入向量 (One-hot，代表自己的目标选择)
        self.X = np.zeros(M_MAX)    # 共识状态向量 (代表全网平均分配比例)
        self.prev_grad = np.zeros(M_MAX) 
        self.prev_U = np.zeros(M_MAX)
        self.alpha = ALPHA_MIN

    def update_state_and_adapt_alpha(self, neighbor_contribution, w_ii):
        """
        基于加速度（梯度变化量）的分布式自适应逻辑
        """
        # 1. 计算当前梯度 (Current Gradient)
        # 梯度 = 预测的演进方向 - 当前状态
        current_grad = (w_ii * self.X + neighbor_contribution) - self.X
        
        # 2. 计算梯度的变化量 (Change in Gradient / Acceleration)
        # 我们关注的是梯度向量本身的变动程度
        grad_change = np.linalg.norm(current_grad - self.prev_grad)
        
        # 3. 触发机制
        triggered = False
        
        # A. 主动触发：自身任务改变 (这个依然保留，因为这是最直接的信号)
        if not np.array_equal(self.U, self.prev_U):
            triggered = True
        
        # B. 被动触发：检测加速度突变
        # 当 grad_change 很大时，说明收敛曲线发生了“拐点”
        if grad_change > GRADIENT_CHANGE_THRESHOLD:  # 建议阈值设得比原先更小一些
            triggered = True
            
        if triggered:
            # print(f"Drone {self.id} triggered: GradChange={grad_change:.4f}")
            self.alpha = ALPHA_MAX
        else:
            self.alpha = max(ALPHA_MIN, self.alpha - ALPHA_DECAY)
        
        # 4. 执行更新
        tentative_X = self.X + current_grad # 这其实就是原先的 (w_ii * X + neighbor_sum)
        self.X = (1 - self.alpha) * tentative_X + self.alpha * self.U
        
        # 5. 记录状态供下次使用
        self.prev_grad = current_grad.copy()
        self.prev_U = self.U.copy()

    def set_active(self, status):
        self.active = status
        if not status:
            # 突然死亡：自身数据直接清零，不通知任何人，不执行优雅退出
            self.U = np.zeros(M_MAX)
            self.X = np.zeros(M_MAX)
            self.prev_X = np.zeros(M_MAX)

    def assign_target(self, target_id):
        self.U = np.zeros(M_MAX)
        if target_id >= 0 and target_id < M_MAX:
            self.U[target_id] = 1.0 # 1代表分配了1架（自己）去攻击该目标

class Swarm:
    def __init__(self):
        self.drones = [Drone(i) for i in range(N_MAX)]

    def get_active_indices(self):
        return[i for i, d in enumerate(self.drones) if d.active]

    def get_actual_totals(self):
        """获取真实的全局分配总数（上帝视角，用于对比基准）"""
        total = np.zeros(M_MAX)
        for d in self.drones:
            if d.active:
                total += d.U
        return total

    def step(self):
        active_idx = self.get_active_indices()
        N_alive = len(active_idx)
        if N_alive == 0: return

        # 1. 构建动态拓扑 (活着的无人机构建环形拓扑通信)
        adj = {i: [] for i in active_idx}
        if N_alive > 1:
            for idx in range(N_alive):
                me = active_idx[idx]
                left = active_idx[(idx - 1) % N_alive]
                right = active_idx[(idx + 1) % N_alive]
                adj[me] = [left, right]

        # 缓存当前时刻所有人的状态，确保同步更新
        current_X_map = {i: self.drones[i].X.copy() for i in active_idx}

        for i in active_idx:
            drone = self.drones[i]
            neighbors = adj[i]
            
            # 计算局部 MH 权重
            my_deg = len(neighbors)
            w_ii = 1.0
            neighbor_sum = np.zeros(M_MAX)
            
            for nj in neighbors:
                nj_deg = len(adj[nj])
                w_ij = 1.0 / (max(my_deg, nj_deg) + 1.0)
                neighbor_sum += w_ij * current_X_map[nj]
                w_ii -= w_ij
            
            # 调用无人机内部的自适应更新逻辑
            drone.update_state_and_adapt_alpha(neighbor_sum, w_ii)

def run_simulation():
    swarm = Swarm()
    time_steps = 200
    
    # 记录数据用于画图
    history_actual = []
    history_estimated =[] # 我们记录一直存活的 2 号无人机的内部估计值
    history_alpha = [] # 新增：记录 Alpha 曲线
    
    # ================= [T=0] 初始化阶段 =================
    print("[T=0] 初始化：我方起飞。攻击目标 0, 1, 2")
    for i in range(8): swarm.drones[i].set_active(True)
    swarm.drones[0].assign_target(0)
    swarm.drones[1].assign_target(2)
    swarm.drones[2].assign_target(1)
    swarm.drones[3].assign_target(3)
    swarm.drones[4].assign_target(3)
    swarm.drones[5].assign_target(4)
    swarm.drones[6].assign_target(4)
    # 此时真实期望为：敌0有2架，敌1有2架，敌2有1架

    for t in range(time_steps):
        # =================[T=50] 事件：友机突然死亡 =================
        if t == 50:
            print(f"\n[T=50] 突发事件：我方无人机 3 突然被击落！(敌1失去攻击者)")
            swarm.drones[3].set_active(False) 
            # 注意：无人机死亡带走了它的X向量，系统产生质量流失，但泄漏共识能自愈

        # ================= [T=100] 事件：友军增援 =================
        if t == 100:
            print(f"\n[T=100] 增援事件：我方无人机 7 加入战场，攻击敌 1")
            swarm.drones[7].set_active(True)
            swarm.drones[7].assign_target(1)

        # ================= [T=150] 事件：战术转移 =================
        if t == 150:
            print(f"\n[T=150] 战术事件：发现新敌机 3，我方 1 放弃敌 0，转而攻击敌 3")
            swarm.drones[0].assign_target(3)

        # 执行一次共识迭代
        swarm.step()
        
        # 记录真实值
        actual = swarm.get_actual_totals()
        history_actual.append(actual.copy())
        # 记录 2 号无人机的估计值 (平均共识比例 X_i * 全局存活数量 N_alive)
        # 我们假设 N_alive 估计是精确的（没有延迟）
        estimated_total = swarm.drones[1].X * len(swarm.get_active_indices())
        history_estimated.append(estimated_total.copy())
        history_alpha.append(swarm.drones[1].alpha)

    # ================= 绘图 =================
    history_actual = np.array(history_actual)
    history_estimated = np.array(history_estimated)
    
    # 创建子图，高度比例为 2:1
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, 
                                   gridspec_kw={'height_ratios': [2, 1]})
    
    colors = ['r', 'g', 'b', 'orange']
    for enemy_id in range(4):
        ax1.plot(history_actual[:, enemy_id], '--', color=colors[enemy_id], alpha=0.3, 
                 linewidth=3, label=f'Enemy {enemy_id} (Actual)')
        ax1.plot(history_estimated[:, enemy_id], '-', color=colors[enemy_id], 
                 linewidth=2, label=f'Enemy {enemy_id} (Est by Drone 0)')

    # 标记事件点
    for ax in [ax1, ax2]:
        ax.axvline(x=50, color='gray', linestyle=':', alpha=0.6)
        ax.axvline(x=100, color='gray', linestyle=':', alpha=0.6)
        ax.axvline(x=150, color='gray', linestyle=':', alpha=0.6)

    ax1.set_title("Adaptive Leaky Consensus in Swarm", fontsize=16)
    ax1.set_ylabel("Drone Counts", fontsize=12)
    ax1.legend(loc='upper right', ncol=2, fontsize=10)
    ax1.grid(True, alpha=0.2)
    ax1.set_ylim(-0.2, 3.5)

    # 绘制 Alpha 曲线
    ax2.plot(history_alpha, color='purple', linewidth=2, label='Alpha (Drone 0)')
    ax2.fill_between(range(time_steps), history_alpha, ALPHA_MIN, color='purple', alpha=0.1)
    ax2.set_ylabel("Adaptive Alpha", fontsize=12)
    ax2.set_xlabel("Communication Steps", fontsize=12)
    ax2.set_ylim(0, 0.4)
    ax2.grid(True, alpha=0.2)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_simulation()