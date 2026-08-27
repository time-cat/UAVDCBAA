import numpy as np
import itertools
import time
import random
import matplotlib.pyplot as plt
from MDAC import DistributedAgent
from admm1 import DistributedAgent1
# ==========================================
# 1. 基础配置
# ==========================================
class Config:
    NUM_BLUE = 15  # 15 22
    NUM_RED = 15   # 10 15
    GAMMA = 3.0
    SPACE_LIMIT = {'x': [-2.5, 2.5], 'y': [-2.5, 2.5], 'z': [0, 2.5]}
    GROUND_STATION = np.array([0, 0, 0])
    
    # 仿真参数
    MAX_TIME_STEPS = 20
    COMM_INTERVALS = [1, 2]  # 随机通信频率范围

# ==========================================
# 2. 环境与数学工具
# ==========================================
class InterceptionEnv:
    def __init__(self):
        # np.random.seed(62) # 固定随机种子以便复现
        self.blue_pos = np.random.uniform(-2.5, 2.5, (Config.NUM_BLUE, 3))
        self.red_pos = np.random.uniform(-2.5, 2.5, (Config.NUM_RED, 3))
        self.blue_pos[:, 2] = np.random.uniform(0, 2.5, Config.NUM_BLUE)
        self.red_pos[:, 2] = np.random.uniform(0, 2.5, Config.NUM_RED)
        
        self.W = self._compute_W()
        self.C = self._compute_C()
        self.H = self._compute_H()

    def _compute_H(self):
        H = np.zeros((Config.NUM_BLUE, Config.NUM_RED))
        for i in range(Config.NUM_BLUE):
            for j in range(Config.NUM_RED):
                dist = np.linalg.norm(self.blue_pos[i] - self.red_pos[j])
                # H[i, j] = np.clip(np.exp(-0.5 * dist), 0.1, 0.9)
                H[i, j] = np.random.uniform(0.1, 0.9)
        return H

    def _compute_W(self):
        W = np.zeros((Config.NUM_BLUE, Config.NUM_RED))
        for i in range(Config.NUM_BLUE):
            for j in range(Config.NUM_RED):
                d_ij = np.linalg.norm(self.blue_pos[i] - self.red_pos[j])
                d_jg = np.linalg.norm(self.red_pos[j] - Config.GROUND_STATION)
                W[i, j] = d_ij - 1.5/(d_jg + 0.1)
        return W

    def _compute_C(self):
        C = np.zeros((Config.NUM_BLUE, Config.NUM_RED, Config.NUM_RED))
        for j in range(Config.NUM_RED):
            for k in range(Config.NUM_RED):
                d_jk = np.linalg.norm(self.red_pos[j] - self.red_pos[k])
                d_kg = np.linalg.norm(self.red_pos[k] - Config.GROUND_STATION)
                C[:, j, k] = d_jk - 1.5/(d_kg + 0.1)
        return 3.0*C

    def get_objective(self, M):
        """ 计算给定 M 和 N 列表的目标函数值 """
        k = np.sum(self.H * M, axis=0)
        k_l = np.sum(np.log(1 - self.H + 1e-9) * M, axis=0)
        
        N_list = []
        for i in range(Config.NUM_BLUE):
            s_i = (self.H[i] * M[i] / (k + 1e-9)) * (1 - np.exp(k_l))
            target_vec = M[i] - s_i
            Ni = np.zeros((Config.NUM_RED, Config.NUM_RED))
            for r in range(Config.NUM_RED):
                Ni[r, :] = water_filling_projection(target_vec[r], self.C[i, r, :], Config.GAMMA)
            N_list.append(Ni)
        term1 = np.sum(self.W * M)
        term2 = 0
        for i in range(Config.NUM_BLUE):
            ni = N_list[i]
            term2 += np.sum(self.C[i] * ni) + (Config.GAMMA/2) * np.linalg.norm(ni, 'fro')**2
        return term1 + term2


# 通用数学算法：注水算法 (Water-filling / Simplex Projection)
# ==========================================
def water_filling_projection(target_sum, cost_vec, gamma):
    """
    求解 min <C, n> + gamma/2 ||n||^2  s.t. sum(n) = target_sum, 0 <= n <= 1
    这是分布式和集中式必须通用的核心求解器
    """
    v = -cost_vec / gamma
    # 二分查找拉格朗日乘子 lambda
    low, high = -10.0, 10.0 # 初始范围，根据 C 和 gamma 的量级调整
    for _ in range(30): 
        mid = (low + high) / 2
        n_trial = np.clip(v + mid, 0, 1)
        if np.sum(n_trial) > target_sum:
            high = mid
        else:
            low = mid
    return np.clip(v + high, 0, 1)

# ==========================================
# 3. 集中式最优求解 (Baseline)
# ==========================================
def solve_centralized_optimal(env):
    """ 遍历所有分配可能，并对每种分配计算最优的 N_i """
    # 生成所有可能的分配矩阵 M (每行只有一个1)
    possible_m_rows = np.eye(Config.NUM_RED)
    all_M_configs = list(itertools.product(possible_m_rows, repeat=Config.NUM_BLUE))
    
    best_J = float('inf')
    best_M = None
    best_N = None

    for M_tuple in all_M_configs:
        M = np.array(M_tuple)
        k = np.sum(env.H * M, axis=0)
        k_l = np.sum(np.log(1 - env.H + 1e-9) * M, axis=0)
        
        N_list = []
        for i in range(Config.NUM_BLUE):
            s_i = (env.H[i] * M[i] / (k + 1e-9)) * (1 - np.exp(k_l))
            target_vec = M[i] - s_i
            Ni = np.zeros((Config.NUM_RED, Config.NUM_RED))
            for r in range(Config.NUM_RED):
                Ni[r, :] = water_filling_projection(target_vec[r], env.C[i, r, :], Config.GAMMA)
            N_list.append(Ni)
        
        current_J = env.get_objective(M)
        if current_J < best_J:
            best_J = current_J
            best_M = M
            best_N = N_list
            
    return best_J, best_M, best_N

# ==========================================
# 4. 随机分配算法 (Baseline)
# ==========================================
def solve_random_assignment(env):
    """ 每个无人机随机选择一个目标，并计算对应的最优 N_i """
    M = np.zeros((Config.NUM_BLUE, Config.NUM_RED))
    for i in range(Config.NUM_BLUE):
        target_idx = random.randint(0, Config.NUM_RED - 1)
        M[i, target_idx] = 1.0
        
    k = np.sum(env.H * M, axis=0)
    k_l = np.sum(np.log(1 - env.H + 1e-9) * M, axis=0)
    
    N_list = []
    for i in range(Config.NUM_BLUE):
        s_i = (env.H[i] * M[i] / (k + 1e-9)) * (1 - np.exp(k_l))
        target_vec = M[i] - s_i
        Ni = np.zeros((Config.NUM_RED, Config.NUM_RED))
        for r in range(Config.NUM_RED):
            Ni[r, :] = water_filling_projection(target_vec[r], env.C[i, r, :], Config.GAMMA)
        N_list.append(Ni)
        
    J_val = env.get_objective(M)
    return J_val, M

# ==========================================
# 4. 贪心分配算法 (Baseline)
# ==========================================
def solve_greedy_assignment(env):
    """ 
    贪心算法：每个无人机只根据 W_i 选取代价最小的目标。
    决策时不考虑第二阶段的拥塞或注水成本。
    """
    M = np.zeros((Config.NUM_BLUE, Config.NUM_RED))
    for i in range(Config.NUM_BLUE):
        # 仅根据 term1 的权重 W_i 进行贪心选择
        best_target = np.argmin(env.W[i])
        M[i, best_target] = 1.0
        
    k = np.sum(env.H * M, axis=0)
    k_l = np.sum(np.log(1 - env.H + 1e-9) * M, axis=0)
    
    N_list = []
    for i in range(Config.NUM_BLUE):
        s_i = (env.H[i] * M[i] / (k + 1e-9)) * (1 - np.exp(k_l))
        target_vec = M[i] - s_i
        Ni = np.zeros((Config.NUM_RED, Config.NUM_RED))
        for r in range(Config.NUM_RED):
            Ni[r, :] = water_filling_projection(target_vec[r], env.C[i, r, :], Config.GAMMA)
        N_list.append(Ni)
        
    J_val = env.get_objective(M)
    return J_val, M

# ==========================================
# 5. 分布式 CBAA 决策器 (适配离线测试环境)
# ==========================================
class CBAAAgent:
    def __init__(self, agent_id, env_data, num_red):
        self.agent_id = agent_id
        self.NUM_RED = num_red
        
        # ==========================================
        # 核心修改：允许“多对一”的槽位机制
        # ==========================================
        self.MAX_SLOTS_PER_TARGET = 2  # 每个目标允许最多 2 个无人机同时攻击 (10*2=20 > 15 保证大家都有目标)
        self.TOTAL_SLOTS = self.NUM_RED * self.MAX_SLOTS_PER_TARGET
        
        self.W_i = env_data['W_i']
        
        # 出价和赢家数组扩展为 TOTAL_SLOTS 长度
        self.y = np.full(self.TOTAL_SLOTS, -1e9) 
        self.z = np.full(self.TOTAL_SLOTS, -1, dtype=int) 
        
        self.my_assignment_slot = -1 # 记录赢得的具体“虚拟槽位”
        
        self.next_comm_time = 0
        self.inbox =[]
        self.m_i = np.zeros(self.NUM_RED)
        self.n_i = np.zeros((self.NUM_RED, self.NUM_RED))
        self.mn_history = []
        self.cost_history =[]

    def prepare_message(self):
        return {'y': self.y.copy(), 'z': self.z.copy()}

    def receive_message(self, msg):
        self.inbox.append(msg)

    def compute_step(self):
        # -------------------------------------------------------
        # Phase 2: Consensus (处理邻居消息)
        # -------------------------------------------------------
        for msg in self.inbox:
            peer_y = msg['y']
            peer_z = msg['z']
            for s in range(self.TOTAL_SLOTS):
                if peer_y[s] > self.y[s]:
                    self.y[s] = peer_y[s]
                    self.z[s] = peer_z[s]
                elif abs(peer_y[s] - self.y[s]) < 1e-6:
                    if peer_z[s] < self.z[s] or self.z[s] == -1:
                        self.z[s] = peer_z[s]
        self.inbox =[]
        
        # 检查自己的槽位是否被抢走
        if self.my_assignment_slot != -1:
            if self.z[self.my_assignment_slot] != self.agent_id:
                self.my_assignment_slot = -1

        # -------------------------------------------------------
        # Phase 1: Auction (尝试竞标)
        # -------------------------------------------------------
        if self.my_assignment_slot == -1:
            best_val = -float('inf')
            best_slot = -1
            
            # 遍历所有虚拟槽位
            for s in range(self.TOTAL_SLOTS):
                target_idx = s // self.MAX_SLOTS_PER_TARGET  # 映射回真实的红方目标ID
                c_is = -self.W_i[target_idx]  # 对该目标的所有槽位出价相同
                
                if c_is > self.y[s] + 1e-6:
                    if c_is > best_val:
                        best_val = c_is
                        best_slot = s
            
            if best_slot != -1:
                self.my_assignment_slot = best_slot
                self.y[best_slot] = best_val
                self.z[best_slot] = self.agent_id

        # -------------------------------------------------------
        # 更新输出矩阵
        # -------------------------------------------------------
        self.m_i = np.zeros(self.NUM_RED)
        if self.my_assignment_slot != -1:
            real_target = self.my_assignment_slot // self.MAX_SLOTS_PER_TARGET
            self.m_i[real_target] = 1.0
            self.cost_history.append(self.W_i[real_target])
        else:
            self.cost_history.append(0.0)
            
        self.mn_history.append({'m': self.m_i.copy(), 'n': self.n_i.copy()})

def run_cbaa_simulation(env, adj_matrix):
    """专门为 CBAA 算法封装的仿真引擎"""
    agents =[CBAAAgent(i, {'W_i': env.W[i]}, num_red=Config.NUM_RED) for i in range(Config.NUM_BLUE)]

    for t in range(Config.MAX_TIME_STEPS):
        # 1. 通信阶段
        for i in range(Config.NUM_BLUE):
            if t >= agents[i].next_comm_time: # 修改为 >= 防止死锁
                msg = agents[i].prepare_message()
                for recipient_id in range(Config.NUM_BLUE):
                    if i != recipient_id and adj_matrix[i, recipient_id] == 1:
                        agents[recipient_id].receive_message(msg)
                agents[i].next_comm_time = t + random.choice(Config.COMM_INTERVALS)
                
        # 2. 计算阶段
        for agent in agents:
            agent.compute_step()

    # 汇总结果
    m_final = np.array([a.m_i for a in agents])
    
    # 构建兼容历史结构，用于外部绘图或对齐
    global_costs =[]
    num_iters = len(agents[0].mn_history)
    for t in range(num_iters):
        if t == 0: continue
        M_t = np.stack([agents[i].mn_history[t]['m'] for i in range(Config.NUM_BLUE)])
        global_costs.append(env.get_objective(M_t))

    all_agents_true_costs =[]
    all_agents_local_costs =[]
    for i in range(Config.NUM_BLUE):
        all_agents_true_costs.append([agents[i].cost_history[t] for t in range(len(agents[i].cost_history))])
        all_agents_local_costs.append(agents[i].cost_history)

    history_data = {
        'global_costs': global_costs,
        'agents_true_costs': all_agents_true_costs,
        'agents_local_costs': all_agents_local_costs
    }

    return env.get_objective(m_final), m_final, history_data

# ==========================================
# 6. 异步仿真引擎
# ==========================================
def run_distributed_simulation(env, adj_matrix, INERTIA):

    # 初始化智能体
    agents = [DistributedAgent(i, {
        'W_i': env.W[i], 'C_i': env.C[i], 'H_i': env.H[i]
    }, GAMMA=Config.GAMMA, NUM_RED=Config.NUM_RED, INERTIA=INERTIA) for i in range(Config.NUM_BLUE)]

    for t in range(Config.MAX_TIME_STEPS):
        # 1. 通信阶段
        for i in range(Config.NUM_BLUE):
            if t == agents[i].next_comm_time:
                # 广播消息
                msg = agents[i].prepare_message()
                for recipient_id in range(Config.NUM_BLUE):
                    if i != recipient_id and adj_matrix[i, recipient_id] == 1:
                        agents[recipient_id].receive_message(msg)
                
                # 更新下一次通信时间
                agents[i].next_comm_time = t + random.choice(Config.COMM_INTERVALS)
        # print(agents[0].degree)
        # 2. 计算阶段
        for agent in agents:
            agent.compute_step()

    # 汇总结果
    m_final = np.array([a.m_i for a in agents])
    n_final = [a.n_i for a in agents]

    # 1. 计算全局真实代价
    global_costs = []
    num_iters = len(agents[0].mn_history)
    for t in range(num_iters):
        if t == 0: continue
        M_t = np.stack([agents[i].mn_history[t]['m'] for i in range(Config.NUM_BLUE)])
        k = np.sum(env.H * M_t, axis=0)
        k_l = np.sum(np.log(1 - env.H + 1e-9) * M_t, axis=0)
        N_list_t =[]
        for i in range(Config.NUM_BLUE):
            s_i = (env.H[i] * M_t[i] / (k + 1e-9)) * (1 - np.exp(k_l))
            target_vec = M_t[i] - s_i
            Ni = np.zeros((Config.NUM_RED, Config.NUM_RED))
            for r in range(Config.NUM_RED):
                Ni[r, :] = water_filling_projection(target_vec[r], env.C[i, r, :], Config.GAMMA)
            N_list_t.append(Ni)
        global_costs.append(env.get_objective(M_t))

    # 2. 计算并收集每个智能体的局部数据
    all_agents_true_costs =[]
    all_agents_local_costs =[]
    
    for i in range(Config.NUM_BLUE):
        agent_true_costs =[]
        # 遍历历史记录计算真实的本地代价
        for t in range(len(agents[i].mn_history)):
            m_it = agents[i].mn_history[t]['m']
            n_it = agents[i].mn_history[t]['n']
            cost_w = np.sum(env.W[i] * m_it)            
            cost_v = np.sum(env.C[i] * n_it) + (Config.GAMMA / 2) * np.linalg.norm(n_it, 'fro')**2
            agent_true_costs.append(cost_w + cost_v)
            
        all_agents_true_costs.append(agent_true_costs)
        # 获取局部迭代目标函数值变化（假设 MDAC.py 中保存为了 cost_history）
        all_agents_local_costs.append(agents[i].cost_history if hasattr(agents[i], 'cost_history') else[])

    # 3. 将所有历史数据打包成字典
    history_data = {
        'global_costs': global_costs,
        'agents_true_costs': all_agents_true_costs,
        'agents_local_costs': all_agents_local_costs
    }

    # 返回目标值、决策矩阵、历史数据字典
    return env.get_objective(m_final), m_final, history_data


# ==========================================
# 6. 主程序
# ==========================================
if __name__ == "__main__":
    for itr in range(20):
        # 创建环境
        env = InterceptionEnv()
        
        # # 1. 集中式最优解
        # print("正在计算集中式最优分配（遍历所有组合）...")
        # start_c = time.time()
        # j_opt, m_opt, _ = solve_centralized_optimal(env)
        # end_c = time.time()
        # print(f"集中式最优 J_d: {j_opt:.4f} (耗时: {end_c-start_c:.4f}s)")
        # # print("最优分配矩阵 M:\n", m_opt)

        # 2. 随机分配算法
        print("正在计算随机分配结果...")
        j_rand, m_rand = float('inf'), None
        for k in range(20):
            j_rand_, m_rand_ = solve_random_assignment(env)
            if j_rand > j_rand_:
                j_rand, m_rand = j_rand_, m_rand_
        print(f"随机分配 J_d: {j_rand:.4f}")
        # print("随机分配矩阵 M:\n", m_rand)

        # 3. 贪心分配算法 (仅考虑 W)
        print("正在计算局部贪心分配...")
        j_greedy, m_greedy = solve_greedy_assignment(env)
        print(f"局部贪心 J_d: {j_greedy:.4f}")

        # 4. 分布式算法仿真
        # 初始化全连接邻接矩阵
        adj_matrix_1 = np.ones((Config.NUM_BLUE, Config.NUM_BLUE))
        # 初始化环状通信邻接矩阵
        adj_matrix_2 = np.zeros((Config.NUM_BLUE, Config.NUM_BLUE))
        for i in range(Config.NUM_BLUE):
            left_neighbor  = (i - 1) % Config.NUM_BLUE
            right_neighbor = (i + 1) % Config.NUM_BLUE
            adj_matrix_2[i, left_neighbor] = 1
            adj_matrix_2[i, right_neighbor] = 1
        # 初始化无通信邻接矩阵
        adj_matrix_3 = np.zeros((Config.NUM_BLUE, Config.NUM_BLUE))

        print("正在计算分布式分配结果...")
        # j_dist, m_dist, history_data = run_distributed_simulation(env, adj_matrix_1, INERTIA=0.0)
        # print(f"分布式ADMM J_d: {j_dist:.4f}\n")
        # j_dist, m_dist, history_data = run_distributed_simulation(env, adj_matrix_1, INERTIA=0.2)
        # print(f"分布式ADMM J_d: {j_dist:.4f}\n")
        j_dist, m_dist, history_data = run_distributed_simulation(env, adj_matrix_2, INERTIA=0.0)
        print(f"分布式ADMM J_d: {j_dist:.4f}\n")
        # j_dist, m_dist, history_data = run_distributed_simulation(env, adj_matrix_2, INERTIA=0.2)
        # print(f"分布式ADMM J_d: {j_dist:.4f}\n")
        j_dist, m_dist, history_data  = run_distributed_simulation(env, adj_matrix_2, INERTIA=None)
        print(f"分布式ADMM J_d: {j_dist:.4f}\n")
        # j_dist, m_dist, history_data = run_distributed_simulation(env, adj_matrix_3, INERTIA=0.0)
        # print(f"分布式ADMM J_d: {j_dist:.4f}\n")
        # print("分布式分配矩阵 M:\n", m_dist)