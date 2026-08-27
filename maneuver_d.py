import numpy as np
import copy

class DManeuverAction:
    def __init__(self, g=9.81, horizon=1.2, dt=0.2):
        self.g, self.T_p, self.dt = g, horizon, dt

        # 约束和权重
        self.constraints = {'v_min': 10.0, 'h_min': 40.0, 'v_max': 70.0, 'a_max': 16.0}
        self.weights = {'w_energy': 8.0, 'w_smooth': 400.0, 'w_progress': 3.0, 'w_threat': 100, 'w_att': 0.6, 'w_rep': 0.6, 'w_vb': 3.0, 'w_hb': 3.0}

        # --- 1. 定义离散化维度 ---
        a_samples = np.linspace(0.0, 20.0, 6)
        thetadot_samples = np.deg2rad(np.linspace(-20.0, 20.0, 5))
        psidot_samples = np.deg2rad(np.linspace(-45.0, 45.0, 5))
        # --- 2. 构成动作库矩阵 ---
        self.actions = self._generate_library(thetadot_samples, psidot_samples, a_samples)
        print(f"Maneuver Library initialized with {len(self.actions)} actions.")

    def _generate_library(self, thetadot_samples, psidot_samples, a_samples):
        """生成离散动作组合矩阵"""
        library = []
        for a in a_samples:
            for t_dot in thetadot_samples:
                for p_dot in psidot_samples:
                    library.append([a, t_dot, p_dot])
        return np.array(library)

    def predict_state(self, uav_model, start_state, action_u):
        """
        在规划时域 T_p 内，假设执行该机动参数，预测最终状态
        """
        temp_state = np.copy(start_state)
        steps = int(self.T_p / self.dt)
        u = np.array(action_u, dtype=np.float64)
        for _ in range(steps):
            u[0] = np.clip(u[0], 0, uav_model.a_max)
            u[1] = np.clip(u[1], -np.pi/6, np.pi/6)
            u[2] = np.clip(u[2], -np.pi/4, np.pi/4)
            # 调用模型动力学计算导数
            state_dot = uav_model.dynamics(temp_state, u)
            # 欧拉积分更新
            temp_state += state_dot * self.dt
            temp_state[4] = (temp_state[4] + np.pi) % (2 * np.pi) - np.pi
            temp_state[5] = (temp_state[5] + np.pi) % (2 * np.pi) - np.pi
        return temp_state

    def score_action(self, predicted_state, target_pos, enemies):
        """
        重写的综合打分函数
        注意：分数越高越好
        """
        pos, v_val = predicted_state[0:3], predicted_state[3]
        theta, psi = predicted_state[4],   predicted_state[5]
        
        total_score = 0.0

        # --- 1. Progress: 趋向目标 (对应原来的 w_progress) ---
        dist_to_target = np.linalg.norm(pos - target_pos)
        progress_score = -self.weights['w_progress'] * dist_to_target
        
        # 速度矢量对齐得分：鼓励无人机机头指向目标
        dir_to_target = (target_pos - pos) / (dist_to_target + 1e-3)
        vel_vec = np.array([
            np.cos(theta) * np.cos(psi),
            np.cos(theta) * np.sin(psi),
            np.sin(theta)
        ])
        alignment = np.dot(vel_vec, dir_to_target)
        progress_score += 120 * self.weights['w_progress']  * alignment  # 1.0 为完美对齐，-1.0 为反向
        
        total_score += progress_score

        # --- 2. Avoidance: 敌机避障 ---
        threat_score = 0.0
        if enemies and dist_to_target > 800.0:
            for enemy in enemies:
                # 预测敌机未来位置（简化处理：当前位置 + 速度*预测时域）
                e_pos_pred = enemy.pos_vec + enemy.vel_vec * self.T_p
                dist_to_enemy = np.linalg.norm(pos - e_pos_pred)
                
                # 避障逻辑：越近代价越大，呈反比例
                if dist_to_enemy < 3000.0:  # 威胁半径
                    threat_score -= self.weights['w_threat'] * 300000 / (dist_to_enemy + 500)

        total_score += threat_score

        # --- 3. Soft Constraints: 高度与速度边界 (对应原来的 w_vb, w_hb) ---
        constraint_score = 0.0
        # 高度边界
        h_min_margin = self.constraints['h_min'] + 100.0
        if pos[2] < h_min_margin:
            constraint_score -= self.weights['w_hb'] * (h_min_margin - pos[2])**2
        # 速度边界
        v_min_margin = self.constraints['v_min'] + 5.0
        if v_val < v_min_margin:
            constraint_score -= self.weights['w_vb'] * (v_min_margin - v_val)**2
            
        total_score += constraint_score

        return total_score

    def select_best_action(self, uav_model, start_state, target_pos, target_vel, enemies):
        """
        遍历动作库，预测并评分，返回最优机动参数
        """
        best_score = -float('inf')
        best_u = None
        
        # 遍历库中所有离散动作
        for u in self.actions:
            # 1. 预测后的状态
            pred_s = self.predict_state(uav_model, start_state, u)
            if (pred_s[4] > np.pi/4) or (pred_s[4] < -np.pi/4):  # 越界检查
                continue
            # 2. 根据目标位置打分
            score = self.score_action(pred_s, target_pos + target_vel * self.T_p / 2, enemies)
            # 3. 选择最高分
            if score > best_score:
                best_score = score
                best_u = u
                
        return best_u
