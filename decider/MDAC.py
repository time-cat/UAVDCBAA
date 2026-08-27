import numpy as np
import itertools
import time
import random

class DistributedAgent:
    def __init__(self, agent_id, local_data, GAMMA, NUM_RED, INERTIA):
        self.id = agent_id
        self.W_i = local_data['W_i']
        self.C_i = local_data['C_i']
        self.H_i = local_data['H_i']
        self.GAMMA   = GAMMA     
        self.NUM_RED = NUM_RED   
        self.INERTIA = INERTIA   

        # --- 决策变量 ---
        self.m_i = np.zeros(self.NUM_RED)
        start_idx = agent_id % self.NUM_RED
        self.m_i[start_idx] = 1.0
        self.n_i = np.zeros((self.NUM_RED, self.NUM_RED))
        
        # --- 对偶变量 & 辅助变量 ---
        # 注意：如果不需要硬约束总和，y 可以去掉或设为固定惩罚
        self.y = np.zeros(self.NUM_RED)
        self.y_l = np.zeros(self.NUM_RED)
        self.prev_m_idx = start_idx

        # --- 一致性算法状态变量 (Consensus State) ---
        self.next_comm_time = 0
        # 1. 记录上一时刻的贡献，用于计算 Innovation (u_new - u_old)
        self.prev_h_m = self.H_i * self.m_i
        self.prev_l_m = np.log(1 - self.H_i + 1e-9) * self.m_i
        
        # 2. 对全局【平均值】的估计 initialized with local value
        self.gu_avg_est = self.prev_h_m.copy()
        self.gl_avg_est = self.prev_l_m.copy()
        
        # --- 网络规模动态估计 (Cardinality Estimation) ---
        # 生成一个持久的随机探针 (Exponential distribution)
        self.PROBE_SIZE = 40
        self.local_probe = np.random.exponential(scale=1.0, size=self.PROBE_SIZE)
        self.min_probe_est = self.local_probe.copy()
        self.estimated_N = 1.0 
        
        # 通信相关
        self.inbox = {} 
        self.cost_history = []
        self.mn_history = [{'m': self.m_i.copy(), 'n': self.n_i.copy()}]

        # 邻居缓存与时间管理
        self.degree = 0
        self.neighbors_cache = {} # 缓存结构: {neighbor_id: {'msg': message_content, 'timestamp': step_count}}
        self.internal_step = 0   # 内部时间步计数器
        self.NEIGHBOR_TIMEOUT = 2 # 2次通信以内视为有效邻居

    def prepare_message(self):
        """ 发送：平均值估计 + 探针最小值 """
        return {
            'id': self.id,
            'gu_avg_est': self.gu_avg_est,
            'gl_avg_est': self.gl_avg_est,
            'probe_vec': self.min_probe_est,
            'degree': self.degree
        }

    def receive_message(self, msg):
        self.inbox[msg['id']] = msg

    def _water_filling_projection(self, target_sum, cost_vec, gamma):
        """ 投影求解: min <C, n> + gamma/2 ||n||^2 s.t. sum(n)=target """
        v = -cost_vec / gamma
        low, high = -10.0, 10.0 
        # 稍微增加迭代次数以提高精度
        for _ in range(40): 
            mid = (low + high) / 2
            n_trial = np.clip(v + mid, 0, 1)
            if np.sum(n_trial) > target_sum:
                high = mid
            else:
                low = mid
        return np.clip(v + high, 0, 1)

    def compute_step(self):
        # =======================================================
        # Phase 1: 信息聚合与状态估计 (Consensus & Estimation)
        # =======================================================
        self.internal_step += 1
        
        # [Step 1] 维护缓存：仅用于判断“谁是活跃邻居”从而计算度数
        # 1. 将新消息的时间戳更新到缓存
        for nid, msg in self.inbox.items():
            self.neighbors_cache[nid] = {'timestamp': self.internal_step}
            
        # 2. 统计活跃邻居数量 (用于确定 MH 权重的分母)
        # 只要 2 步以内有通信，就算作我的邻居 (Stable Degree)
        active_neighbor_count = 0
        for nid, data in self.neighbors_cache.items():
            if self.internal_step - data['timestamp'] <= self.NEIGHBOR_TIMEOUT:
                active_neighbor_count += 1
        self.degree = active_neighbor_count
        
        # [Step 2] 准备共识变量
        all_probes = [self.min_probe_est] 
        weighted_gu_sum = np.zeros_like(self.gu_avg_est)
        weighted_gl_sum = np.zeros_like(self.gl_avg_est)
        total_neighbor_weight = 0
        
        # 标记是否收到消息
        has_messages = len(self.inbox) > 0

        # [关键修改]
        # 度数 (Current Degree)由【缓存】决定 -> 保证权重分母稳定
        # 数据 (Data) 由【信箱】决定 -> 保证数据实时，不使用过期数据
        
        # --- 遍历 Inbox (实时通信) ---
        for nid, msg in self.inbox.items():
            # 1. 收集探针 (Min-Consensus)
            all_probes.append(msg['probe_vec'])
            
            # 2. 计算权重 (MH Weights)
            neighbor_degree = msg['degree']
            neighbor_gu = msg['gu_avg_est']
            neighbor_gl = msg['gl_avg_est']
            
            # [MH 核心公式]
            # 分母使用“稳定度数” (active_neighbor_count)，避免因单次丢包导致权重剧烈变化
            # w_ij = 1 / (max(d_i, d_j) + 1)
            w_ij = 1.0 / (max(self.degree, neighbor_degree) + 1)
            
            weighted_gu_sum += w_ij * neighbor_gu
            weighted_gl_sum += w_ij * neighbor_gl
            
            # 累计这一轮实际参与计算的邻居权重
            total_neighbor_weight += w_ij

        # --- 1.2 Min-Consensus 更新 ---
        all_probes_matrix = np.array(all_probes)
        self.min_probe_est = np.min(all_probes_matrix, axis=0)
        sum_of_mins = np.sum(self.min_probe_est)
        if sum_of_mins > 1e-9:
            raw_N = (self.PROBE_SIZE - 1) / sum_of_mins
            self.estimated_N = 0.1 * self.estimated_N + 0.9 * raw_N

        # --- 1.3 Average Consensus 更新 ---
        if has_messages:
            # [关键] 动态调整自权重
            # w_ii = 1 - sum(w_ij_realtime)
            # 这样保证了：即使某个活跃邻居这轮没发消息，我们只是把它的权重份额暂时归还给自己(w_ii变大)
            # 而不会因为缺少数据导致总和不为1
            w_ii = 1.0 - total_neighbor_weight
            
            # 理论上 w_ii 不会小于 0，因为 inbox 是 active_neighbors 的子集
            if w_ii < 0: w_ii = 0 
            
            # 更新估计值
            self.gu_avg_est = weighted_gu_sum + w_ii * self.gu_avg_est
            self.gl_avg_est = weighted_gl_sum + w_ii * self.gl_avg_est
        
        # 清空信箱 (只处理实时的)
        self.inbox = {}
            
        # 1.4 恢复全局总和估计
        gu_global_est = self.gu_avg_est * self.estimated_N
        gl_global_est = self.gl_avg_est * self.estimated_N

        # =======================================================
        # Phase 2: 决策优化 (Local Optimization)
        # =======================================================
        if self.INERTIA is not None:
            INERTIA = self.INERTIA
        else:
            safe_N = max(self.estimated_N, 6.0)
            INERTIA = (self.GAMMA + np.max(self.C_i)) * self.NUM_RED / (33 * safe_N)

        best_cost = float('inf')
        best_j = -1
        best_Ni = None
        
        for j in range(self.NUM_RED):
            m_candidate = np.zeros(self.NUM_RED)
            m_candidate[j] = 1.0
            
            # 预测
            current_h_m = self.H_i * m_candidate
            current_l_m = np.log(1 - self.H_i + 1e-9) * m_candidate
            
            gu_pred = gu_global_est - self.prev_h_m + current_h_m
            gl_pred = gl_global_est - self.prev_l_m + current_l_m
            
            # 分母保护
            denom = gu_pred[j] if gu_pred[j] > 1e-8 else 1e+8
            s_val = (self.H_i[j] / denom) * (1.0 - np.exp(gl_pred[j]))
            
            # 注水
            target_diff = m_candidate.copy()
            target_diff[j] -= s_val 
            n_row = self._water_filling_projection(target_diff[j], self.C_i[j, :], self.GAMMA)
            
            # 代价计算
            term1 = np.dot(self.W_i, m_candidate)
            term2 = np.dot(self.C_i[j, :], n_row) + (self.GAMMA/2) * np.sum(n_row**2)
            term3 = INERTIA if j != self.prev_m_idx else 0
            
            total_cost = term1 + term2 + term3
            
            if total_cost < best_cost:
                best_cost = total_cost
                best_j = j
                best_Ni = np.zeros((self.NUM_RED, self.NUM_RED))
                best_Ni[j, :] = n_row

        # =======================================================
        # Phase 4: 状态更新与 Innovation
        # =======================================================
        self.m_i = np.zeros(self.NUM_RED)
        self.m_i[best_j] = 1.0
        self.n_i = best_Ni
        self.prev_m_idx = best_j
        
        new_h_m = self.H_i * self.m_i
        new_l_m = np.log(1 - self.H_i + 1e-9) * self.m_i

        # Innovation Step (DAC)
        self.gu_avg_est += (new_h_m - self.prev_h_m) 
        self.gl_avg_est += (new_l_m - self.prev_l_m)

        self.prev_h_m = new_h_m
        self.prev_l_m = new_l_m
        
        self.cost_history.append(best_cost)
        self.mn_history.append({'m': self.m_i.copy(), 'n': self.n_i.copy()})