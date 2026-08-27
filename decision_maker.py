import numpy as np
import random
import re
import copy
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from abc import ABC, abstractmethod
import logging
import os
import json

import pickle
from scipy.interpolate import RegularGridInterpolator

from agents import UAVConfig, TrackInfo, ObjState

class InterceptProbEstimator:
    def __init__(self, table_path="intercept_lookup.pkl"):
        with open(table_path, "rb") as f:
            d_js_grid, d_ij_grid, angle_grid, probs = pickle.load(f)
            
        # 使用 Scipy 的规则网格插值器
        self.interpolator = RegularGridInterpolator(
            (d_js_grid, d_ij_grid, angle_grid), probs,
            bounds_error=False, fill_value=None  # 允许边缘外推
        )

    def predict(self, d_js, d_ij, angle_rad):
        angle_rad = abs(angle_rad)
        if angle_rad > np.pi: angle_rad = 2 * np.pi - angle_rad
        # 查询插值表，计算只需几微秒
        return float(self.interpolator((d_js, d_ij, angle_rad)))
    
# ==========================================
# 决策器基类
# ==========================================
class BaseDecisionMaker(ABC):
    def __init__(self, agent_cfg: UAVConfig):
        self.agent_id = agent_cfg.uav_id
        self.agent_commr = agent_cfg.comm_radius
        self.agent_deter = agent_cfg.dete_radius
        
    @abstractmethod
    def decide(self, t, my_state, friends, enemies, standby_pos):
        pass

    def send(self):
        """获取需要广播的算法数据"""
        return None

    def receive(self, data):
        """处理接收到的邻居算法数据"""
        pass

# ==========================================
# 算法 1: 随机分配
# ==========================================
class RandomDecisionMaker(BaseDecisionMaker):
    def __init__(self, agent_cfg: UAVConfig):
        super().__init__(agent_cfg)
        self.current_target_id = None

    def decide(self, t, my_state, friends, enemies, standby_pos):
        if not enemies:
            return None
        # 检查当前目标是否还活着
        target_exists = False
        if self.current_target_id:
            for e in enemies:
                if e.agent_id == self.current_target_id:
                    target_exists = True
                    break
        # 如果没有目标或目标失效，随机选一个
        if not target_exists:
            self.current_target_id = random.choice(enemies).agent_id
        return self.current_target_id

# ==========================================
# 算法 2: 局部贪心
# ==========================================
class GreedyDecisionMaker(BaseDecisionMaker):
    def __init__(self, agent_cfg: UAVConfig):
        super().__init__(agent_cfg)

    def decide(self, t, my_state, friends, enemies, standby_pos):
        if not enemies:
            return None
            
        my_pos = my_state.pos_vec if hasattr(my_state, 'pos_vec') else my_state
        
        best_dist = float('inf')
        best_target = None

        for e in enemies:
            d = np.linalg.norm(my_pos - e.pos_vec)
            if d < best_dist:
                best_dist = d
                best_target = e
        
        if best_target:
            return best_target.agent_id
        return None

# # ==========================================
# # 算法 4: 分布式 CBAA (Consensus-Based Auction Algorithm)
# # ==========================================
# class CBAADecisionMaker(BaseDecisionMaker):
#     def __init__(self, agent_cfg: UAVConfig):
#         super().__init__(agent_cfg)
#         self.NUM_SLOTS = 25
        
#         # CBAA 核心变量
#         self.winning_bids = np.zeros(self.NUM_SLOTS) # y_i: 记录每个槽位的最高出价
#         self.winners = np.full(self.NUM_SLOTS, -1, dtype=int) # z_i: 记录每个槽位的赢家ID
        
#         self.my_assignment = -1  # x_i: 我当前选中的目标索引
#         self.my_bid_value = 0.0
        
#         self.agent_numeric_id = int((re.search(r'(\d+)', self.agent_id)).group(1))
#         self.inbox = {}

#     def _get_slot_index(self, agent_id_str):
#         return int((re.search(r'(\d+)', agent_id_str)).group(1))

#     def decide(self, t, my_state, friends, enemies, standby_pos):
#         if not enemies:
#             self.my_assignment = -1
#             return None

#         # -------------------------------------------------------
#         # Phase 2: Consensus (处理上一轮收到的邻居出价)
#         # -------------------------------------------------------
#         for peer_id, data in self.inbox.items():
#             peer_y = data['y']
#             peer_z = data['z']
#             for j in range(self.NUM_SLOTS):
#                 # 如果邻居的出价比我知道的高，更新我的信息
#                 if peer_y[j] > self.winning_bids[j]:
#                     self.winning_bids[j] = peer_y[j]
#                     self.winners[j] = peer_z[j]
#                 # 如果出价相同，按ID顺序（打破平局规则）
#                 elif abs(peer_y[j] - self.winning_bids[j]) < 1e-6:
#                     if peer_z[j] < self.winners[j]:
#                         self.winners[j] = peer_z[j]

#         # 检查我的目标是否被别人抢走了
#         if self.my_assignment != -1:
#             if self.winners[self.my_assignment] != self.agent_numeric_id:
#                 self.my_assignment = -1 # 输了，放弃
#                 self.my_bid_value = 0.0

#         # -------------------------------------------------------
#         # Phase 1: Auction (如果目前没任务，尝试竞标)
#         # -------------------------------------------------------
#         if self.my_assignment == -1:
#             best_val, best_j = -float('inf'), -1
            
#             my_pos = my_state.pos_vec
#             for e in enemies:
#                 j = self._get_slot_index(e.agent_id)
#                 # 计算我的出价: 基础分(10.0) - 距离代价
#                 dist = np.linalg.norm(my_pos - e.pos_vec) * 0.001
#                 c_ij = 100 + 10.0 * (-dist/2.0) # 距离越近出价越高
                
#                 # 如果我的出价能超过当前最高价
#                 if c_ij > self.winning_bids[j]:
#                     if c_ij > best_val:
#                         best_val, best_j = c_ij, j
            
#             if best_j != -1:
#                 self.my_assignment = best_j
#                 self.my_bid_value = best_val
#                 self.winning_bids[best_j] = best_val
#                 self.winners[best_j] = self.agent_numeric_id

#         self.inbox = {} # 清空收件箱

#         # 映射回具体对象
#         if self.my_assignment != -1:
#             for e in enemies:
#                 if self._get_slot_index(e.agent_id) == self.my_assignment:
#                     return e.agent_id
#         return None

#     def send(self):
#         return {
#             "id": self.agent_id,
#             "y": self.winning_bids.copy(),
#             "z": self.winners.copy()
#         }

#     def receive(self, data):
#         if data: self.inbox[data["id"]] = data


@dataclass
class CbaaFsa:
    """CBAA友方态势表项类"""
    target_idx: int       # 当前锁定的目标索引 (-1代表待命)
    pos: np.ndarray       # 友机位置
    ts: float             # 时间戳

class CBAADecisionMaker(BaseDecisionMaker):
    def __init__(self, agent_cfg: UAVConfig):
        super().__init__(agent_cfg)
        self.NUM_SLOTS = 25
        
        # 核心改动：删除全局账本，改为维护带时间戳的友方态势
        self.friends_sa: Dict[int, CbaaFsa] = {} 
        
        self.my_assignment = -1  # 当前选中的目标索引，-1代表待命
        self.agent_numeric_id = int((re.search(r'(\d+)', self.agent_id)).group(1))

    def _get_slot_index(self, agent_id_str):
        return int((re.search(r'(\d+)', agent_id_str)).group(1))

    def decide(self, t, my_state, friends, enemies, standby_pos):
        e_dict = {}
        e_pos_map = {}
        if enemies:
            for e in enemies:
                j = self._get_slot_index(e.agent_id)
                e_dict[j] = e
                e_pos_map[j] = e.pos_vec

        winning_costs = np.ones(self.NUM_SLOTS) * 9999
        for fid, fsa in self.friends_sa.items():
            j = fsa.target_idx
            if j != -1 and j in e_pos_map:
                computed_cost = np.linalg.norm(fsa.pos - e_pos_map[j]) * 0.001
                if computed_cost < winning_costs[j]:
                    winning_costs[j] = computed_cost

        R = np.full(self.NUM_SLOTS + 1, 99999)  # 初始化奖励向量 R，最后一个分量为 Standby
        R[-1] = 30.0
        for j, e in e_dict.items():
            my_bid = np.linalg.norm(my_state.pos_vec - e_pos_map[j]) * 0.001
            delta = my_bid - winning_costs[j]
            term1, term2 = my_bid, 9999.0 * (delta + abs(delta))
            R[j] = term1 + term2
            
        best_j = int(np.argmin(R))

        if best_j == self.NUM_SLOTS:
            self.friends_sa[self.agent_numeric_id] = CbaaFsa(
                target_idx=-1,
                pos=my_state.pos_vec.copy(),
                ts=t
            )
            return None
        else:
            self.friends_sa[self.agent_numeric_id] = CbaaFsa(
                target_idx=best_j,
                pos=my_state.pos_vec.copy(),
                ts=t
            )
            return e_dict[best_j].agent_id

    def send(self):
        return {
            'friends_sa': copy.deepcopy(self.friends_sa)
        }

    def receive(self, data):
        for fid, fsa in data['friends_sa'].items():
            existing = self.friends_sa.get(fid)
            if existing is None or fsa.ts > existing.ts:
                self.friends_sa[fid] = fsa


# ==========================================
# 算法 3: 分布式 MDAC 
# ==========================================
@dataclass
class Fsa:
    """友方态势表项类"""
    target: Optional[int]
    pj: Optional[float]  # 对target的拦截概率
    commr: float         # 该无人机的通信半径
    deter: float         # 该无人机的侦察半径
    ts: float            # 该信息的时间戳

class DDFODecisionMaker(BaseDecisionMaker):
    def __init__(self, agent_cfg: UAVConfig):
        super().__init__(agent_cfg)
        # 算法超参数
        self.NUM_SLOTS = 30
        self.friends_sa: Dict[str, Fsa] = {}
        self.prob_estimator = InterceptProbEstimator() 
        self.parm = {'lambda_a1': 1.0, 'lambda_b1': 0.1, 'lambda_lf': 99999.0, 'gamma': 0.1, 'by_b': 30.0}
        if "DDFO_OPT_PARAMS" in os.environ:
            opt_params = json.loads(os.environ["DDFO_OPT_PARAMS"])
            self.parm.update(opt_params)
            
    def _get_slot_index(self, agent_id_str):
        return int((re.search(r'(\d+)$', agent_id_str)).group(1))

    def _water_filling_projection(self, target_sum, cost_vec, gamma):
        v = -cost_vec / gamma
        low, high = -10.0, 10.0 
        for _ in range(30): 
            mid = (low + high) / 2
            n_trial = np.clip(v + mid, 0, 1)
            if np.sum(n_trial) > target_sum:
                high = mid
            else:
                low = mid
        return np.clip(v + high, 0, 1)

    def _compute_local_matrices(
        self, my_state: ObjState, enemies: List[TrackInfo], standby_pos: np.ndarray,
    ):
        """计算 P_i, W_i, C_i 矩阵"""
        my_pos = my_state.pos_vec
        gs_pos = np.array([0.0, 0.0, 120.0])
        P_i = np.zeros(self.NUM_SLOTS+1)
        W_i = np.ones(self.NUM_SLOTS+1) * 9999999
        C_i = np.ones((self.NUM_SLOTS+1, self.NUM_SLOTS+1)) * 9999999
        
        visible_idx = []
        visible_pos = {}
        e_dict = {}

        for enemy in enemies:
            idx = self._get_slot_index(enemy.agent_id)
            e_pos = enemy.pos_vec
            visible_idx.append(idx)
            visible_pos[idx] = e_pos
            e_dict[idx] = enemy
            # 计算充分通信侦察条件下的拦截先验概率 P_base
            vec_e_to_me, vec_e_to_gs = my_pos - e_pos, gs_pos - e_pos
            d_me, d_gs = np.linalg.norm(vec_e_to_me), np.linalg.norm(vec_e_to_gs)
            if d_me > 1e-5 and d_gs > 1e-5:
                cos_theta = np.clip(np.dot(vec_e_to_me, vec_e_to_gs)/(d_me*d_gs), -1.0, 1.0)
                angle_rad = np.arccos(cos_theta)  # 夹角区间为 [0, π]
            else:
                angle_rad = 0.0
            P_base = self.prob_estimator.predict(d_gs, d_me, angle_rad)
            # 最终期望成功率
            P_i[idx] = np.clip(P_base, 0.01, 0.99)
            # 计算直接代价矩阵 W_i
            W_i[idx] = self.parm["lambda_a1"] * 0.001 * d_me
        # 计算转移代价矩阵 C_i
        for j in visible_idx:
            for k in visible_idx:
                C_i[j, k] = self.parm["lambda_b1"] * (0.001 * np.linalg.norm(visible_pos[j] - visible_pos[k]))
                
        # 考虑待命决策
        W_i[self.NUM_SLOTS] = self.parm["by_b"]
        for k in visible_idx:
            C_i[self.NUM_SLOTS, k] = self.parm["lambda_b1"] * (0.001 * np.linalg.norm(visible_pos[k] - standby_pos))
        visible_idx.append(self.NUM_SLOTS)  # 这得最后加上
        return P_i, W_i, C_i, visible_idx, e_dict

    def decide(
        self, t: float, my_state: ObjState, friends: List[TrackInfo], enemies: List[TrackInfo], standby_pos: np.ndarray
    ):
        if not enemies:
            self.friends_sa[self.agent_id] = Fsa(None, None, self.agent_commr, self.agent_deter, t)
            return None

        # 提取友机、敌机位置，用于后续计算距离阻力，自适应火力分配比例 K (四舍五入)
        K = max(1, int(len(friends) / len(enemies) + 0.5))
        friend_pos_map = {f.agent_id: f.pos_vec for f in friends}
        enemy_pos_map = {self._get_slot_index(e.agent_id): e.pos_vec for e in enemies}
        
        # Phase 1: 分布式信息融合
        g_p, g_l = np.zeros(self.NUM_SLOTS+1), np.zeros(self.NUM_SLOTS+1)
        target_costs_pool = {idx: [] for idx in range(self.NUM_SLOTS + 1)}
        for fid, fsa in self.friends_sa.items():
            if (fsa.target is None): continue
            if fid != self.agent_id:  # 对于 g_p 和 g_l 注意排除自身
                g_p[fsa.target] += fsa.pj
                g_l[fsa.target] += np.log(1 - fsa.pj + 1e-9)
            if fsa.target in enemy_pos_map: # 让 g_r[j] 记录友军的最小代价作为阻力
                if fid in friend_pos_map:
                    cost = 0.001 * np.linalg.norm(friend_pos_map[fid] - enemy_pos_map[fsa.target])
                    target_costs_pool[fsa.target].append(cost)
                else:
                    target_costs_pool[fsa.target].append(0.5)
        # 3. 数学化协商机制：计算每个目标的“准入门槛” L  通过填充 K 个虚拟高代价席位，利用排序自动确立第 K 名的出价作为门栏
        L_i = np.zeros(self.NUM_SLOTS+1)
        for j in range(self.NUM_SLOTS+1):
            # 将现实出价与 K 个虚拟席位混合
            all_bids = sorted(target_costs_pool[j] + [9999.0] * K)
            L_i[j] = all_bids[K - 1]

        # Phase 2: 目标评估
        P_i, W_i, C_i, visible_idx, e_dict = self._compute_local_matrices(
            my_state, enemies, standby_pos
        )
        best_j, best_candidate_cost = -2, np.inf # 用于在我能合法抢到的目标中，挑一个代价最小的
        for j in visible_idx:
            # 计算联合拦截的注水代价
            s_val = (P_i[j] / max(g_p[j] + P_i[j], 1e-8)) * (1.0 - np.exp(g_l[j] + np.log(1 - P_i[j] + 1e-9)))
            n_row = self._water_filling_projection(1.0 - s_val, C_i[j, :], self.parm["gamma"])
            # 计算评估代价值（直接代价项、拥塞代价项、转移代价项）
            term1 = W_i[j]
            term2 = self.parm["lambda_lf"] * (W_i[j] - L_i[j] + abs(W_i[j] - L_i[j]))
            term3 = np.dot(C_i[j, :], n_row) + (self.parm["gamma"] / 2.0) * np.sum(n_row**2)
            eval_cost = term1 + term2 + term3
            # 在所有能赢下的目标中，挑选最优的 (代价最小)
            if eval_cost < best_candidate_cost:
                best_j, best_candidate_cost = j, eval_cost
            
        # Phase 3: 更新状态并发布决定
        if best_j != self.NUM_SLOTS:
            self.friends_sa[self.agent_id] = Fsa(best_j, P_i[best_j], self.agent_commr, self.agent_deter, t)
            return e_dict[best_j].agent_id
        else:
            self.friends_sa[self.agent_id] = Fsa(None, None, self.agent_commr, self.agent_deter, t)
            return None
            
    def send(self):
        return {
            'friends_sa': copy.deepcopy(self.friends_sa),
        }

    def receive(self, data):
        for fid, fsa in data['friends_sa'].items():
            existing = self.friends_sa.get(fid)
            if existing is None or fsa.ts > existing.ts:
                self.friends_sa[fid] = fsa
            

# # ==========================================
# # 算法 3: 分布式 MDAC 
# # ==========================================
# @dataclass
# class Fsa:
#     """友方态势表项类"""
#     target: Optional[int]
#     pj: Optional[float]  # 对target的拦截概率
#     commr: float         # 该无人机的通信半径
#     deter: float         # 该无人机的侦察半径
#     ts: float            # 该信息的时间戳

# class DDFODecisionMaker(BaseDecisionMaker):
#     def __init__(self, agent_cfg: UAVConfig):
#         super().__init__(agent_cfg)
#         # 算法超参数
#         self.NUM_SLOTS = 30
#         self.friends_sa: Dict[str, Fsa] = {}
#         self.prob_estimator = InterceptProbEstimator() 
#         self.parm = {'lambda_a1': 1.0, 'lambda_b1': 0.0, 'lambda_lf': 99999.0, 'gamma': 0.001, 'by_k': 0.0, 'by_b': 30.0, 'c_decay': 0.0, 'd_decay': 0.0}
#         if "DDFO_OPT_PARAMS" in os.environ:
#             opt_params = json.loads(os.environ["DDFO_OPT_PARAMS"])
#             self.parm.update(opt_params)
            
#     def _get_slot_index(self, agent_id_str):
#         return int((re.search(r'(\d+)$', agent_id_str)).group(1))

#     def _water_filling_projection(self, target_sum, cost_vec, gamma):
#         v = -cost_vec / gamma
#         low, high = -10.0, 10.0 
#         for _ in range(30): 
#             mid = (low + high) / 2
#             n_trial = np.clip(v + mid, 0, 1)
#             if np.sum(n_trial) > target_sum:
#                 high = mid
#             else:
#                 low = mid
#         return np.clip(v + high, 0, 1)

#     def _build_network_topology(self, my_pos: np.ndarray, friends: List[TrackInfo]):
#         """
#         构建集群网络拓扑并计算多跳路由概率
#         返回: node_infos (节点属性列表), P_path (各节点到我的最大连通概率), num_nodes (节点数量)
#         """
#         # 1. 提取所有网络节点 (自己 + 友方)
#         node_infos = [{"id": self.agent_id, "pos": my_pos, "commr": self.agent_commr, "deter": self.agent_deter}]
#         for f in friends:
#             f_fsa = self.friends_sa.get(f.agent_id)
#             node_infos.append({
#                 "id": f.agent_id, 
#                 "pos": f.pos_vec, 
#                 "commr": f_fsa.commr if f_fsa else self.agent_commr,
#                 "deter": f_fsa.deter if f_fsa else self.agent_deter
#             })
            
#         num_nodes = len(node_infos)
#         pos_matrix = np.array([n["pos"] for n in node_infos])
        
#         # 2. 构建通信链路概率矩阵 C_mat (局部紧密度)
#         C_mat = np.zeros((num_nodes, num_nodes))
#         for i in range(num_nodes):
#             for j in range(num_nodes):
#                 if i == j:
#                     C_mat[i, j] = 1.0
#                 else:
#                     d_ij = np.linalg.norm(pos_matrix[i] - pos_matrix[j])
#                     commr_i = node_infos[i]["commr"]
#                     if d_ij <= commr_i:
#                         # 通信范围内使用距离占比的平方模拟物理衰减计算链路稳健性
#                         C_mat[i, j] = np.exp(-self.parm["c_decay"] * (d_ij / commr_i)**2)
#                     else:
#                         C_mat[i, j] = 0.0
                        
#         # 3. 计算多跳路由概率 P_path (整体网络连通性)
#         # 使用动态规划求解所有节点到达节点 0 ("我") 的最大连通概率 (Max Probability Path)
#         P_path = np.zeros(num_nodes)
#         P_path[0] = 1.0
#         for _ in range(num_nodes - 1): # 最多松弛 N-1 次
#             for i in range(num_nodes):
#                 for j in range(num_nodes):
#                     if P_path[i] * C_mat[i, j] > P_path[j]:
#                         P_path[j] = P_path[i] * C_mat[i, j]
                        
#         return node_infos, P_path
    
#     def _compute_local_matrices(
#         self, my_state: ObjState, enemies: List[TrackInfo], standby_pos: np.ndarray,
#         node_infos: List[dict], P_path: np.ndarray
#     ):
#         """计算 P_i, W_i, C_i 矩阵"""
#         my_pos = my_state.pos_vec
#         gs_pos = np.array([0.0, 0.0, 120.0])
#         P_i = np.zeros(self.NUM_SLOTS+1)
#         W_i = np.ones(self.NUM_SLOTS+1) * 9999999
#         C_i = np.ones((self.NUM_SLOTS+1, self.NUM_SLOTS+1)) * 9999999
        
#         visible_idx = []
#         visible_pos = {}
#         e_dict = {}

#         for enemy in enemies:
#             idx = self._get_slot_index(enemy.agent_id)
#             e_pos = enemy.pos_vec
#             visible_idx.append(idx)
#             visible_pos[idx] = e_pos
#             e_dict[idx] = enemy
#             # 计算充分通信侦察条件下的拦截先验概率 P_base
#             vec_e_to_me, vec_e_to_gs = my_pos - e_pos, gs_pos - e_pos
#             d_me, d_gs = np.linalg.norm(vec_e_to_me), np.linalg.norm(vec_e_to_gs)
#             if d_me > 1e-5 and d_gs > 1e-5:
#                 cos_theta = np.clip(np.dot(vec_e_to_me, vec_e_to_gs)/(d_me*d_gs), -1.0, 1.0)
#                 angle_rad = np.arccos(cos_theta)  # 夹角区间为 [0, π]
#             else:
#                 angle_rad = 0.0
#             P_base = self.prob_estimator.predict(d_gs, d_me, angle_rad)
#             # 计算基于网络拓扑的链路保持概率 P_track
#             D_k = np.zeros(len(P_path)) # 每个节点看到敌机的侦察边概率
#             for k in range(len(P_path)):
#                 d_ke = np.linalg.norm(node_infos[k]["pos"] - e_pos)
#                 deter_k = node_infos[k]["deter"]
#                 if d_ke <= deter_k: # 侦察范围内计算侦察边稳健性
#                     # 如果是自己(k==0)则为1.0，否则使用指数衰减
#                     D_k[k] = 1.0 if k == 0 else np.exp(-self.parm["d_decay"] * (d_ke / deter_k)**2)
#                 else:
#                     D_k[k] = 0.0
#             P_success_k = D_k * P_path  # 第k个节点看清敌机(D_k) 并且 成功传给我的概率(P_path)
#             P_track = 1.0 - np.prod(1.0 - P_success_k)
#             # 最终期望成功率 = 物理拦截率 * 链路维持概率
#             P_i[idx] = np.clip(P_base, 0.01, 0.99)
#             # 计算直接代价矩阵 W_i
#             W_i[idx] = self.parm["lambda_a1"] * 0.001 * d_me
#         # 计算转移代价矩阵 C_i
#         for j in visible_idx:
#             for k in visible_idx:
#                 dist_jk = 0.001 * np.linalg.norm(visible_pos[j] - visible_pos[k])
#                 C_i[j, k] = self.parm["lambda_b1"] * (-np.exp(-dist_jk / 3.0))
                
#         # 考虑待命决策
#         W_i[self.NUM_SLOTS] = self.parm["by_k"] * 0.001 * np.linalg.norm(my_pos - gs_pos) + self.parm["by_b"]
#         for k in visible_idx:
#             dist_kb = 0.001 * np.linalg.norm(visible_pos[k] - standby_pos)
#             C_i[self.NUM_SLOTS, k] = self.parm["lambda_b1"] * dist_kb
#         visible_idx.append(self.NUM_SLOTS)  # 这得最后加上
#         return P_i, W_i, C_i, visible_idx, e_dict

#     def decide(
#         self, t: float, my_state: ObjState, friends: List[TrackInfo], enemies: List[TrackInfo], standby_pos: np.ndarray
#     ):
#         if not enemies:
#             self.friends_sa[self.agent_id] = Fsa(None, None, self.agent_commr, self.agent_deter, t)
#             return None

#         # Phase 0: 网络拓扑构建
#         node_infos, P_path = self._build_network_topology(my_state.pos_vec, friends)
#         # 提取友机、敌机及待命点的位置，用于后续计算距离阻力
#         friend_pos_map = {f.agent_id: f.pos_vec for f in friends}
#         enemy_pos_map = {self._get_slot_index(e.agent_id): e.pos_vec for e in enemies}
        
#         # Phase 1: 分布式信息融合
#         g_r, g_p, g_l = np.ones(self.NUM_SLOTS+1) * 9999, np.zeros(self.NUM_SLOTS+1), np.zeros(self.NUM_SLOTS+1)
#         for fid, fsa in self.friends_sa.items():
#             if (fsa.target is None): continue
#             if fsa.target in enemy_pos_map: # 让 g_r[j] 记录友军的最小代价作为阻力
#                 if fid in friend_pos_map:
#                     computed_cost = 0.001 * np.linalg.norm(friend_pos_map[fid] - enemy_pos_map[fsa.target])
#                     if computed_cost < g_r[fsa.target]:
#                         g_r[fsa.target] = computed_cost
#                 else:
#                     g_r[fsa.target] = 0.5
#             if fid == self.agent_id: continue  # 对于 g_p 和 g_l 注意排除自身
#             g_p[fsa.target] += fsa.pj
#             g_l[fsa.target] += np.log(1 - fsa.pj + 1e-9)

#         # Phase 2: 目标评估
#         P_i, W_i, C_i, visible_idx, e_dict = self._compute_local_matrices(
#             my_state, enemies, standby_pos, node_infos, P_path
#         )
#         best_j, best_candidate_cost = -2, np.inf # 用于在我能合法抢到的目标中，挑一个代价最小的
#         for j in visible_idx:
#             # 计算联合拦截的注水代价
#             s_val = (P_i[j] / max(g_p[j] + P_i[j], 1e-8)) * (1.0 - np.exp(g_l[j] + np.log(1 - P_i[j] + 1e-9)))
#             n_row = self._water_filling_projection(1.0 - s_val, C_i[j, :], self.parm["gamma"])
#             # 计算评估代价值（直接代价项、拥塞代价项、转移代价项）
#             term1 = W_i[j]
#             term2 = self.parm["lambda_lf"] * (W_i[j] - g_r[j] + abs(W_i[j] - g_r[j]))
#             term3 = np.dot(C_i[j, :], n_row) + (self.parm["gamma"] / 2.0) * np.sum(n_row**2)
#             eval_cost = term1 + term2 + 0 * term3
#             # 在所有能赢下的目标中，挑选最优的 (代价最小)
#             if eval_cost < best_candidate_cost:
#                 best_j, best_candidate_cost = j, eval_cost
            
#         # Phase 3: 更新状态并发布决定
#         if best_j != self.NUM_SLOTS:
#             self.friends_sa[self.agent_id] = Fsa(best_j, P_i[best_j], self.agent_commr, self.agent_deter, t)
#             return e_dict[best_j].agent_id
#         else:
#             self.friends_sa[self.agent_id] = Fsa(None, None, self.agent_commr, self.agent_deter, t)
#             return None
            
#     def send(self):
#         return {
#             'friends_sa': copy.deepcopy(self.friends_sa),
#         }

#     def receive(self, data):
#         for fid, fsa in data['friends_sa'].items():
#             existing = self.friends_sa.get(fid)
#             if existing is None or fsa.ts > existing.ts:
#                 self.friends_sa[fid] = fsa
            