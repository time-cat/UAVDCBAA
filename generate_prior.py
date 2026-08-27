import numpy as np
import pickle
import re
from sklearn.neighbors import KNeighborsRegressor
import os

from agents import UAVConfig, AttackerUAV, DefenderUAV, GroundStation
from simulate import SimulationEngine, SimConfig
from decision_maker import BaseDecisionMaker


num_pairs = 15

# ==========================================
# 1. 定义强制 1v1 的采集决策器
# ==========================================
class Forced1v1DecisionMaker(BaseDecisionMaker):
    """强制 defender_i 只锁定 attacker_i，用于干净地采集单对单数据"""
    def __init__(self, agent_id):
        super().__init__(agent_id)
        # 提取自己的编号
        self.my_idx = int(re.search(r'(\d+)', agent_id).group(1))

    def decide(self, t, my_state, friends, enemies, standby_pos):
        if not enemies:
            return None
        for e in enemies:
            e_idx = int(re.search(r'(\d+)', e.agent_id).group(1))
            if e_idx == self.my_idx:   # 只拦截和自己编号一致的敌机
                return e.agent_id
        return None

# ==========================================
# 2. 覆盖初始化逻辑，运行数据采集仿真
# ==========================================
def run_collection_simulation():
    print("Running Data Collection Simulation...")
    # 临时覆盖 SimConfig
    SimConfig.SIM_DURATION = 360.0
    
    gs_pos = np.array([0, 0, 120])
    gs = GroundStation(gs_pos=gs_pos, dete_radius=15000.0, comm_radius=15000.0)

    attackers, defenders = [],[]
    
    for i in range(num_pairs):
        target_angle = np.random.uniform(0, 2 * np.pi)
        target_r = SimConfig.TARGET_REGION_LEN * np.sqrt(np.random.uniform(0, 1))
        target_pos = np.array([gs_pos[0] + target_r * np.cos(target_angle), gs_pos[1] + target_r * np.sin(target_angle), 60.0])
        
        # 进攻方分布
        init_angle_a = np.random.uniform(0, 2 * np.pi)
        dist_a = np.random.uniform(1000.0, 8000.0)
        height_a = np.random.uniform(1000.0, 6000.0)
        init_pos_a = np.array([gs_pos[0] + dist_a * np.cos(init_angle_a), 
                               gs_pos[1] + dist_a * np.sin(init_angle_a), 
                               height_a])
        heading_a = np.random.uniform(0, 2 * np.pi)
        att_cfg = UAVConfig(f"attacker_{i:02d}", 'attacker', init_pos_a, 40.0, heading_a,
                            SimConfig.ATT_COMM_R, SimConfig.ATT_DETE_R, SimConfig.ATT_KILL_R)
        attackers.append(AttackerUAV(att_cfg, target_pos))

        # 防守方部署
        init_angle_d = np.random.uniform(0, 2 * np.pi)
        dist_d = np.random.uniform(1000.0, 7000.0)
        height_d = np.random.uniform(500.0, 4500.0)
        init_pos_d = np.array([gs_pos[0] + dist_d * np.cos(init_angle_d), 
                               gs_pos[1] + dist_d * np.sin(init_angle_d), 
                               height_d])
        heading_d = np.random.uniform(0, 2 * np.pi)
        def_cfg = UAVConfig(f"defender_{i:02d}", 'defender', init_pos_d, 40.0, heading_d, 
                        SimConfig.DEF_COMM_R, SimConfig.DEF_DETE_R, SimConfig.DEF_KILL_R)
        defender = DefenderUAV(def_cfg, algo_type='cbaa') # 随便传一个，下面替换
        defender.decision_maker = Forced1v1DecisionMaker(def_cfg.uav_id)
        defenders.append(defender)
        
    # 替换引擎的实体
    engine = SimulationEngine(gs, attackers, defenders)
    engine.run()
    
    return engine.log_data

# ==========================================
# 3. 轨迹后处理：提取样本点与最终标签
# ==========================================
def extract_samples_from_log(log_data):
    samples = []
    events = log_data['events']
    
    # 解析结局
    # outcome_dict[attacker_id] = 1 (被拦截/未被拦截) or 0 (炸毁地面站)
    outcome_dict = {f"attacker_{i:02d}": 1 for i in range(num_pairs)}
    for ev in events:
        if ev['type'] == 'TARGET_DESTROYED':
            outcome_dict[ev['att']] = 0
            
    # 回溯时间步
    times = log_data['time']
    gs_pos = np.array([0, 0, 120])
    
    for i in range(num_pairs):
        att_id = f"attacker_{i:02d}"
        def_id = f"defender_{i:02d}"
        outcome = outcome_dict[att_id]
        
        att_states = log_data['attackers'][att_id]
        def_states = log_data['defenders'][def_id]
        
        # 步长重采样（例如每 10 步/1秒 采一个点，避免数据冗余和末端数据偏倚）
        for step_idx in range(0, len(times), 10):
            a_log = att_states[step_idx]
            d_log = def_states[step_idx]
            
            if not a_log['alive'] or not d_log['alive']:
                continue
                
            # 如果防御方还没有发现目标 (target_id 为 None)，说明此时并未进入拦截逻辑，不予记录
            if d_log['target_id'] != att_id:
                continue
                
            e_pos = a_log['state'][0:3]
            my_pos = d_log['state'][0:3]
            
            # 计算三大特征
            vec_e_to_me = my_pos - e_pos
            vec_e_to_gs = gs_pos - e_pos
            d_me = np.linalg.norm(vec_e_to_me)
            d_gs = np.linalg.norm(vec_e_to_gs)
            
            if d_me > 1e-5 and d_gs > 1e-5:
                cos_theta = np.clip(np.dot(vec_e_to_me, vec_e_to_gs)/(d_me*d_gs), -1.0, 1.0)
                angle_rad = np.arccos(cos_theta)
            else:
                angle_rad = 0.0
                
            samples.append([d_gs, d_me, angle_rad, outcome])
            
    return samples

# ==========================================
# 4. 训练概率模型并保存
# ==========================================
if __name__ == "__main__":
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    all_samples = []
    # 积累充足轨迹数据
    for run in range(30):
        log_data = run_collection_simulation()
        samples = extract_samples_from_log(log_data)
        all_samples.extend(samples)
        print(f"Run {run+1} complete. Extracted {len(samples)} valid state points.")
        
    all_samples = np.array(all_samples)
    X = all_samples[:, 0:3] # [d_gs, d_me, angle_rad]
    y = all_samples[:, 3]   # [outcome: 0 or 1]
    
    # 训练 KNN 回归器。KNN在密集的点云中相当于计算“附近k个状态中成功拦截的比例”，完美契合概率估计
    k_neighbors = len(X) // 50
    knn_model = make_pipeline(
        StandardScaler(), 
        KNeighborsRegressor(n_neighbors=k_neighbors, weights='uniform')
    )
    knn_model.fit(X, y)
    
    with open("intercept_model.pkl", "wb") as f:
        pickle.dump(knn_model, f)
        
    print(f"Model trained with {len(X)} trajectory samples. Saved to dynamic_intercept_model.pkl")