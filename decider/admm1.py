# import numpy as np
# import itertools
# import time
# import random

# class DistributedAgent:
#     def __init__(self, agent_id, local_data, GAMMA, NUM_RED, RHO, INERTIA):
#         self.id = agent_id
#         self.W_i = local_data['W_i']
#         self.C_i = local_data['C_i']
#         self.H_i = local_data['H_i']
#         self.GAMMA   = GAMMA     # 转移负载均衡项
#         self.NUM_RED = NUM_RED   # 敌机数量
#         self.RHO     = RHO       # 惩罚参数
#         self.INERTIA = INERTIA   # 惯性系数 (防止震荡)
#         # 决策变量
#         self.m_i = np.zeros(self.NUM_RED)
#         start_idx = agent_id % self.NUM_RED  # 初始化：每个智能体默认选第一个目标，或者随机
#         # start_idx = np.argmin(self.W_i)
#         self.m_i[start_idx] = 1.0
#         self.n_i = np.zeros((self.NUM_RED, self.NUM_RED))
        
#         # 全局状态估计 (Consistency variables)
#         self.z_est = np.zeros(self.NUM_RED) # 估计的全局 sum(h*m)
#         self.zl_est = np.zeros(self.NUM_RED) # 估计的全局 sum(ln(1-h)*m)
        
#         # ADMM 对偶变量
#         self.y = np.zeros(self.NUM_RED)
#         self.y_l = np.zeros(self.NUM_RED)

#         # === [新增 2] 一致性算法所需的状态变量 ===
#         # 本地贡献值的历史记录 (用于计算 Innovation)
#         self.prev_h_m = self.H_i * self.m_i
#         self.prev_l_m = np.log(1 - self.H_i + 1e-9) * self.m_i
#         # 对全局【平均值】的估计 (Estimate of Average)
#         # 初始化为自己的本地值 (假设初始时大家互不知道，只知道自己)
#         self.z_avg_est = self.prev_h_m.copy()
#         self.zl_avg_est = self.prev_l_m.copy()
        
#         # 异步通信维护
#         self.prev_m_idx = start_idx
#         self.next_comm_time = 0
#         self.inbox = {} # {agent_id: message}
        
#         # 记录每一步的局部目标函数值 (用于绘图)
#         self.cost_history = []
#         self.mn_history = [
#             {'m': self.m_i, 'n': self.n_i}
#         ]

#         self.NUM_AGENTS = 30
        
#         # === 网络规模动态估计模块 ===
#         # 生成一个服从指数分布的随机数 (用于 Min-Consensus)
#         # 为了降低方差，实际工程中通常可以用多个随机数的平均，这里演示用1个
#         self.local_probe = np.random.exponential(scale=1.0)
#         # 当前观测到的全局最小值
#         self.min_probe_est = self.local_probe
#         # 估计的 N
#         self.estimated_N = 1.0  # 初始猜测

#     def prepare_message(self):
#         """ 广播自己的贡献部分 """
#         # 注意：这里我们广播的是 h_i * m_i 项，接收方将其相加来估计全局 z
#         # return {
#         #     'id': self.id,
#         #     'h_i_m_i': self.H_i * self.m_i,
#         #     'log_val': np.log(1 - self.H_i + 1e-2) * self.m_i
#         # }
    
#         return {
#             'id': self.id,
#             'z_avg_est': self.z_avg_est,
#             'zl_avg_est': self.zl_avg_est,
#             # [新增] 附带用于估计 N 的探针值
#             'probe_val': self.min_probe_est
#         }

#     def receive_message(self, msg):
#         self.inbox[msg['id']] = msg

#     def _water_filling_projection(self, target_sum, cost_vec, gamma):
#         """
#         求解 min <C, n> + gamma/2 ||n||^2  s.t. sum(n) = target_sum, 0 <= n <= 1
#         等价于: min || n - (-C/gamma) ||^2
#         这是一个单纯形上的投影问题，可以用注水法(二分查找拉格朗日乘子)求解
#         """
#         # Base vector to project: v = -C / gamma
#         v = -cost_vec / gamma
        
#         # 我们需要找到一个标量 lambda (level)，使得 n = clip(v + lambda, 0, 1) 满足 sum(n) = target_sum
#         # 二分查找 lambda
#         low, high = -2, 2 # 足够大的范围
#         for _ in range(30): # 迭代20次通常精度足够
#             mid = (low + high) / 2
#             n_trial = np.clip(v + mid, 0, 1)
#             if np.sum(n_trial) > target_sum:
#                 high = mid
#             else:
#                 low = mid
#         return np.clip(v + high, 0, 1)

#     def compute_step(self):
#         # === [修改] 1. 动态平均一致性 (Dynamic Average Consensus) ===        
#         # 收集邻居的估计值
#         neighbor_z_avgs = []
#         neighbor_zl_avgs = []
#         for nid, msg in self.inbox.items():
#             neighbor_z_avgs.append(msg['z_avg_est'])
#             neighbor_zl_avgs.append(msg['zl_avg_est'])
            
#         # 如果有邻居，进行加权平均 (Consensus Step)
#         # 采用最简单的 Metropolis 或者 均值权重： (sum(neighbors) + self) / (degree + 1)
#         if neighbor_z_avgs:
#             # 聚合邻居和自己
#             sum_z = np.sum(neighbor_z_avgs, axis=0) + self.z_avg_est
#             sum_zl = np.sum(neighbor_zl_avgs, axis=0) + self.zl_avg_est
#             # 更新估计值 (取平均)
#             self.z_avg_est = sum_z / (len(neighbor_z_avgs) + 1)
#             self.zl_avg_est = sum_zl / (len(neighbor_z_avgs) + 1)
            
#         # 将【平均值估计】转换为【总和估计】用于计算 Cost
#         # Global Sum = Average * N
#         z_global_est = self.z_avg_est * self.NUM_AGENTS
#         zl_global_est = self.zl_avg_est * self.NUM_AGENTS

#         # === 2. 对偶变量更新 ===
#         # 使用估计的全局总和进行更新
#         self.y += self.RHO * z_global_est 
#         self.y_l += self.RHO * zl_global_est

#         best_cost = float('inf')
#         best_j = -1
#         best_Ni = None
        
#         # === 3. 寻找最优决策 ===
#         for j in range(self.NUM_RED):
#             m_candidate = np.zeros(self.NUM_RED)
#             m_candidate[j] = 1.0
            
#             # 预测：如果我选了j，全局状态会怎么变？
#             # New Global = Estimated Old Global - My Old Contribution + My New Contribution
#             current_h_m = self.H_i * m_candidate
#             current_l_m = np.log(1 - self.H_i + 1e-9) * m_candidate
            
#             z_pred = z_global_est - self.prev_h_m + current_h_m
#             zl_pred = zl_global_est - self.prev_l_m + current_l_m
            
#             # --- [修复] 分母修正 ---
#             # 必须除以 z_pred[j] (且防止除以0)
#             denom = z_pred[j] if z_pred[j] > 1e-6 else 1e-6
#             s_val = (self.H_i[j] / denom) * (1.0 - np.exp(zl_pred[j]))
            
#             # 注水求解 N
#             target_diff = m_candidate.copy()
#             target_diff[j] -= s_val # 只有第j位有效
            
#             qp_cost = 0
#             temp_Ni = np.zeros((self.NUM_RED, self.NUM_RED))
            
#             # 只需要算第 j 行 (其他行 target_diff 为 0 -> n 为 0)
#             # 但为了代码通用，还是保留循环，或者只算 active 行
#             n_row = self._water_filling_projection(target_diff[j], self.C_i[j, :], self.GAMMA)
#             temp_Ni[j, :] = n_row
#             qp_cost += np.dot(self.C_i[j, :], n_row) + (self.GAMMA/2) * np.sum(n_row**2)

#             # Cost 计算
#             original_cost = np.dot(self.W_i, m_candidate) + qp_cost
#             dual_z = np.dot(self.y, self.H_i * m_candidate) + (self.RHO/2) * np.linalg.norm(z_pred)**2
#             dual_zl = np.dot(self.y_l, np.log(1 - self.H_i + 1e-9) * m_candidate) + (self.RHO/2) * np.linalg.norm(zl_pred)**2
#             inertia_cost = self.INERTIA if j != self.prev_m_idx else 0
            
#             total_cost = original_cost + dual_z + dual_zl + inertia_cost
            
#             if total_cost < best_cost:
#                 best_cost = total_cost
#                 best_j = j
#                 best_Ni = temp_Ni

#         # === 4. 更新本地状态 ===
#         self.m_i = np.zeros(self.NUM_RED)
#         self.m_i[best_j] = 1.0
#         self.n_i = best_Ni
#         self.prev_m_idx = best_j
        
#         # 计算当前的本地贡献
#         new_h_m = self.H_i * self.m_i
#         new_l_m = np.log(1 - self.H_i + 1e-9) * self.m_i

#         # === [关键] Innovation Step (将变化的量加入到估计值中) ===
#         # z_est(t+1) = Consensus(z_est(t)) + (u(t+1) - u(t))
#         # 注意：这里的 z_avg_est 已经是 Consensus 过的了
#         self.z_avg_est += (new_h_m - self.prev_h_m) 
#         self.zl_avg_est += (new_l_m - self.prev_l_m)

#         # 更新历史记录供下一轮使用
#         self.prev_h_m = new_h_m
#         self.prev_l_m = new_l_m
        
#         # 记录
#         self.cost_history.append(best_cost)
#         self.mn_history.append({'m': self.m_i, 'n': self.n_i})

#     def compute_stepn(self):
#         # === 0. 处理动态网络规模估计 (Min-Consensus) ===
#         # 收集邻居的 Probe 值
#         neighbor_probes = [np.random.exponential(scale=1.0)] # 把自己算进去
#         # 原有的平均一致性逻辑
#         neighbor_z_avgs = []
#         neighbor_zl_avgs = []
        
#         for nid, msg in self.inbox.items():
#             neighbor_z_avgs.append(msg['z_avg_est'])
#             neighbor_zl_avgs.append(msg['zl_avg_est'])
#             neighbor_probes.append(msg['probe_val'])
            
#         # 更新最小值 (Min-Consensus)
#         self.min_probe_est = min(neighbor_probes)
        
#         # 计算当前的 N (防止除零)
#         if self.min_probe_est > 1e-6:
#             # 统计学原理：N_hat = 1 / E[min] - 1 (偏差修正后约为 1/min)
#             raw_N = 1.0 / self.min_probe_est
#             # 使用平滑更新防止 N 剧烈跳变
#             self.estimated_N = 0.8 * self.estimated_N + 0.2 * raw_N
                
#         # === 1. 动态平均一致性 (Consensus) ===
#         if neighbor_z_avgs:
#             sum_z = np.sum(neighbor_z_avgs, axis=0) + self.z_avg_est
#             sum_zl = np.sum(neighbor_zl_avgs, axis=0) + self.zl_avg_est
#             degree = len(neighbor_z_avgs)
#             self.z_avg_est = sum_z / (degree + 1)
#             self.zl_avg_est = sum_zl / (degree + 1)
            
#         # === 使用动态估计的 N 来恢复总和 ===
#         # 以前是 self.NUM_AGENTS，现在是 self.estimated_N
#         z_global_est = self.z_avg_est * self.estimated_N
#         zl_global_est = self.zl_avg_est * self.estimated_N

#         # === 2. 对偶变量更新 ===
#         # 使用估计的全局总和进行更新
#         self.y += self.RHO * z_global_est 
#         self.y_l += self.RHO * zl_global_est

#         best_cost = float('inf')
#         best_j = -1
#         best_Ni = None
        
#         # === 3. 寻找最优决策 ===
#         for j in range(self.NUM_RED):
#             m_candidate = np.zeros(self.NUM_RED)
#             m_candidate[j] = 1.0
            
#             # 预测：如果我选了j，全局状态会怎么变？
#             # New Global = Estimated Old Global - My Old Contribution + My New Contribution
#             current_h_m = self.H_i * m_candidate
#             current_l_m = np.log(1 - self.H_i + 1e-9) * m_candidate
            
#             z_pred = z_global_est - self.prev_h_m + current_h_m
#             zl_pred = zl_global_est - self.prev_l_m + current_l_m
            
#             # --- [修复] 分母修正 ---
#             # 必须除以 z_pred[j] (且防止除以0)
#             denom = z_pred[j] if z_pred[j] > 1e-6 else 1e-6
#             s_val = (self.H_i[j] / denom) * (1.0 - np.exp(zl_pred[j]))
            
#             # 注水求解 N
#             target_diff = m_candidate.copy()
#             target_diff[j] -= s_val # 只有第j位有效
            
#             qp_cost = 0
#             temp_Ni = np.zeros((self.NUM_RED, self.NUM_RED))
            
#             # 只需要算第 j 行 (其他行 target_diff 为 0 -> n 为 0)
#             # 但为了代码通用，还是保留循环，或者只算 active 行
#             n_row = self._water_filling_projection(target_diff[j], self.C_i[j, :], self.GAMMA)
#             temp_Ni[j, :] = n_row
#             qp_cost += np.dot(self.C_i[j, :], n_row) + (self.GAMMA/2) * np.sum(n_row**2)

#             # Cost 计算
#             original_cost = np.dot(self.W_i, m_candidate) + qp_cost
#             dual_z = np.dot(self.y, self.H_i * m_candidate) + (self.RHO/2) * np.linalg.norm(z_pred)**2
#             dual_zl = np.dot(self.y_l, np.log(1 - self.H_i + 1e-9) * m_candidate) + (self.RHO/2) * np.linalg.norm(zl_pred)**2
#             inertia_cost = self.INERTIA if j != self.prev_m_idx else 0
            
#             total_cost = original_cost + dual_z + dual_zl + inertia_cost
            
#             if total_cost < best_cost:
#                 best_cost = total_cost
#                 best_j = j
#                 best_Ni = temp_Ni

#         # === 4. 更新本地状态 ===
#         self.m_i = np.zeros(self.NUM_RED)
#         self.m_i[best_j] = 1.0
#         self.n_i = best_Ni
#         self.prev_m_idx = best_j
        
#         # 计算当前的本地贡献
#         new_h_m = self.H_i * self.m_i
#         new_l_m = np.log(1 - self.H_i + 1e-9) * self.m_i

#         # === [关键] Innovation Step (将变化的量加入到估计值中) ===
#         # z_est(t+1) = Consensus(z_est(t)) + (u(t+1) - u(t))
#         # 注意：这里的 z_avg_est 已经是 Consensus 过的了
#         self.z_avg_est += (new_h_m - self.prev_h_m) 
#         self.zl_avg_est += (new_l_m - self.prev_l_m)

#         # 更新历史记录供下一轮使用
#         self.prev_h_m = new_h_m
#         self.prev_l_m = new_l_m
        
#         # 记录
#         self.cost_history.append(best_cost)
#         self.mn_history.append({'m': self.m_i, 'n': self.n_i})


import numpy as np
import itertools
import time
import random

class DistributedAgent1:
    def __init__(self, agent_id, local_data, GAMMA, NUM_RED, RHO, INERTIA):
        self.id = agent_id
        self.W_i = local_data['W_i']
        self.C_i = local_data['C_i']
        self.H_i = local_data['H_i']
        self.GAMMA   = GAMMA     # 转移负载均衡项
        self.NUM_RED = NUM_RED   # 敌机数量
        self.RHO     = RHO       # 惩罚参数
        self.INERTIA = INERTIA   # 惯性系数 (防止震荡)
        # 决策变量
        self.m_i = np.zeros(self.NUM_RED)
        # 初始化：每个智能体默认选第一个目标，或者随机
        start_idx = agent_id % self.NUM_RED
        # start_idx = np.argmin(self.W_i)
        self.m_i[start_idx] = 1.0
        
        self.n_i = np.zeros((self.NUM_RED, self.NUM_RED))
        
        # 历史记录 (用于惯性)
        self.prev_m_idx = start_idx
        
        # 全局状态估计 (Consistency variables)
        self.z_est = np.zeros(self.NUM_RED) # 估计的全局 sum(h*m)
        self.z_l_est = np.zeros(self.NUM_RED) # 估计的全局 sum(ln(1-h)*m)
        
        # ADMM 对偶变量
        self.y = np.zeros(self.NUM_RED)
        self.y_l = np.zeros(self.NUM_RED)
        
        # 异步通信维护
        self.next_comm_time = 0
        self.inbox = {} # {agent_id: message}
        
        # 记录每一步的局部目标函数值 (用于绘图)
        self.cost_history = []
        self.mn_history = [
            {'m': self.m_i, 'n': self.n_i}
        ]

    def prepare_message(self):
        """ 广播自己的贡献部分 """
        # 注意：这里我们广播的是 h_i * m_i 项，接收方将其相加来估计全局 z
        return {
            'id': self.id,
            'h_i_m_i': self.H_i * self.m_i,
            'log_val': np.log(1 - self.H_i + 1e-2) * self.m_i
        }

    def receive_message(self, msg):
        self.inbox[msg['id']] = msg

    def _water_filling_projection(self, target_sum, cost_vec, gamma):
        """
        求解 min <C, n> + gamma/2 ||n||^2  s.t. sum(n) = target_sum, 0 <= n <= 1
        等价于: min || n - (-C/gamma) ||^2
        这是一个单纯形上的投影问题，可以用注水法(二分查找拉格朗日乘子)求解
        """
        # Base vector to project: v = -C / gamma
        v = -cost_vec / gamma
        
        # 我们需要找到一个标量 lambda (level)，使得 n = clip(v + lambda, 0, 1) 满足 sum(n) = target_sum
        # 二分查找 lambda
        low, high = -2, 2 # 足够大的范围
        for _ in range(30): # 迭代20次通常精度足够
            mid = (low + high) / 2
            n_trial = np.clip(v + mid, 0, 1)
            if np.sum(n_trial) > target_sum:
                high = mid
            else:
                low = mid
        return np.clip(v + high, 0, 1)

    def compute_step(self):
        # 1. 聚合全局信息 (维护一个全局负载的估计)
        # 这里的 sum_h_neighbors 应该是所有邻居状态的最新快照之和
        sum_h_neighbors = np.zeros(self.NUM_RED)
        sum_l_neighbors = np.zeros(self.NUM_RED)
        for nid, msg in self.inbox.items():
            sum_h_neighbors += msg['h_i_m_i']
            sum_l_neighbors += msg['log_val']
            
        # 2. 对偶变量更新 (关键：根据当前的过载情况更新“价格”)
        # 假设我们期望每个目标的平均负载是 Config.NUM_BLUE / Config.NUM_RED
        # 这里的 y 是对偶变量，反映了目标的“拥挤程度”
        current_total_z = sum_h_neighbors + (self.H_i * self.m_i)
        # 标准共识ADMM更新: y_i = y_i + rho * (本地贡献 + 邻居贡献 - 目标平均/期望)
        # 简化版：直接对总负载进行惩罚
        self.y += self.RHO * current_total_z 

        current_total_l = sum_l_neighbors + (np.log(1 - self.H_i + 1e-2) * self.m_i)
        self.y_l += self.RHO * current_total_l # RHO_L 可以设得比 RHO 小一点

        best_cost = float('inf')
        best_j = -1
        best_Ni = None
        
        # 3. 寻找最优决策
        for j in range(self.NUM_RED):
            m_candidate = np.zeros(self.NUM_RED)
            m_candidate[j] = 1.0
            
            # 预测选择 j 后的全局负载
            z_pred = sum_h_neighbors + self.H_i * m_candidate
            z_l_pred = sum_l_neighbors + np.log(1 - self.H_i + 1e-2) * m_candidate
            
            # 计算 s_i (利用预测的全局 log 项)
            s_val = self.H_i[j] / (z_pred[j] + 1e-2) * (1.0 - np.exp(z_l_pred[j])) 
            s_i_vec = np.zeros(self.NUM_RED)
            s_i_vec[j] = s_val
            
            # 求解内层 QP (注水法)
            target_diff = m_candidate.copy()
            target_diff[j] -= s_val # 只有第j位有效
            qp_cost = 0
            temp_Ni = np.zeros((self.NUM_RED, self.NUM_RED))
            n_row = self._water_filling_projection(target_diff[j], self.C_i[j, :], self.GAMMA)
            temp_Ni[j, :] = n_row
            qp_cost += np.dot(self.C_i[j, :], n_row) + (self.GAMMA/2) * np.sum(n_row**2)

            # --- 核心改进：ADMM 目标函数 ---
            # 1. 原始代价
            original_cost = np.dot(self.W_i, m_candidate) + qp_cost
            
            # # 2. 对偶代价 (Price of Anarchy): 倾向于避开 y 值（价格）高的目标
            # dual_feedback = np.dot(self.y, self.H_i * m_candidate)
            # # 3. 二次惩罚项 (防止大家同时涌向同一个低价目标)
            # # 实际上是 || H_i*m_i + sum_neighbors - target_z ||^2
            # reg_cost = (self.RHO / 2) * np.linalg.norm(z_pred)**2
            
            # 2. 线性项反馈
            dual_z = np.dot(self.y, self.H_i * m_candidate) + (self.RHO/2) * (z_pred[j]**2)
            # 3. 对数项反馈 (新增)
            dual_zl = self.y_l[j] * np.log(1 - self.H_i[j] + 1e-2) + (self.RHO/2) * (z_l_pred[j]**2)

            # 4. 惯性项 (抑制震荡)
            inertia_cost = self.INERTIA if j != self.prev_m_idx else 0
            
            total_cost = original_cost + dual_z + dual_zl + inertia_cost
            
            if total_cost < best_cost:
                best_cost = total_cost
                best_j = j
                best_Ni = temp_Ni

        # 更新本地状态
        self.m_i = np.zeros(self.NUM_RED)
        self.m_i[best_j] = 1.0
        self.n_i = best_Ni
        self.prev_m_idx = best_j
        
        # 记录真实目标函数（供绘图）
        self.cost_history.append(best_cost)
        self.mn_history.append(
            {'m': self.m_i, 'n': self.n_i},
        )