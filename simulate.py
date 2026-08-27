import os
import time
import pickle
import numpy as np
from typing import List, Dict, Any

# 导入自定义类
from agents import UAVConfig, AttackerUAV, DefenderUAV, GroundStation

# ==========================================
# 1. 仿真参数配置
# ==========================================
class SimConfig:
    SIM_DURATION = 100.0
    DT = 0.1
    SAVE_PATH = os.environ.get("SIM_SAVE_PATH", "simulation_data.pkl") 
    
    ATT_DETE_R, ATT_COMM_R, ATT_KILL_R = 3000.0, 3000.0, 150.0
    DEF_DETE_R, DEF_COMM_R, DEF_KILL_R = 3000.0, 3000.0, 150.0
    TARGET_REGION_LEN = 2500

    # 进攻方配置
    ATTACKER_FORMATION_LINE = 'line'
    ATTACKER_FORMATION_GRID = 'grid'
    
    # 防御方配置
    DEFENDER_FORMATION_RING = 'ring'
    DEFENDER_FORMATION_DOME = 'dome'


# ==========================================
# 2. 核心仿真引擎 (Simulation Engine)
# ==========================================
class SimulationEngine:
    def __init__(self, gs, attackers, defenders):
        self.gs, self.attackers, self.defenders = gs, attackers, defenders
        self.dt = SimConfig.DT
        self.total_steps = int(SimConfig.SIM_DURATION / self.dt)
        self.t = 0.0
        self.log_data = self._init_logger()

    def _init_logger(self) -> Dict[str, Any]:
        log = {
            'config': {'dt': SimConfig.DT, 'duration': SimConfig.SIM_DURATION},
            'metadata': {a.cfg.uav_id: {'role': 'attacker', 'target_pos': a.target_pos} for a in self.attackers},
            'time':[], 'ground_station': [], 'events':[],
            'attackers': {a.cfg.uav_id:[] for a in self.attackers},
            'defenders': {d.cfg.uav_id:[] for d in self.defenders}
        }
        return log

    def _get_active_entities(self):
        entities =[]
        if self.gs.alive: entities.append(self.gs)
        active_atts = [a for a in self.attackers if a.alive]
        active_defs = [d for d in self.defenders if d.alive]
        entities.extend(active_atts)
        entities.extend(active_defs)
        return active_atts, active_defs, entities

    def run(self):
        print(f"Start Simulation: {self.total_steps} steps, {SimConfig.SIM_DURATION}s")
        start_real_time = time.time()
        
        for step in range(self.total_steps):
            self.t = step * self.dt
            if step % 20 == 0:  # 每秒打印一次
                print(f"Simulation Time: {self.t:.2f} s")

            active_atts, active_defs, active_entities = self._get_active_entities()
            if not active_entities:
                print("All entities dead. Stopping.")
                break

            # 仿真流水线
            self._phase_percept(active_entities)
            self._phase_communicate(active_defs)
            self._phase_action(active_entities)
            self._phase_arbitrate(active_atts, active_defs)
            self._phase_logging()

        self._save_results(start_real_time)

    def _phase_percept(self, active_entities):
        all_states = [ent.get_state() for ent in active_entities]
        for ent in active_entities:
            ent.perceive(all_states, self.t)

    def _phase_communicate(self, active_defs):
        comm_nodes = list(active_defs)
        comm_nodes.append(self.gs)
        messages =[msg for ent in comm_nodes if (msg := ent.generate_message(self.t))]
        for ent in comm_nodes:
            ent.receive_messages(messages)

    def _phase_action(self, active_entities):
        for ent in active_entities:
            if hasattr(ent, 'step'):
                ent.step(self.t, self.dt)

    def _phase_arbitrate(self, active_atts, active_defs):
        # 1. 进攻方撞击地面目标判定
        if active_atts:
            for att in active_atts:
                if np.linalg.norm(att.pos_vec - att.target_pos) < SimConfig.ATT_KILL_R:
                    att.alive = False
                    self.log_data['events'].append({'t': self.t, 'type': 'TARGET_DESTROYED', 'att': att.cfg.uav_id, 'pos': self.gs.pos_vec.tolist()})
                    print(f"\n[t={self.t:.2f}] TARGET DESTROYED by {att.cfg.uav_id}!")
        # 2. 防御方拦截判定
        if active_defs and active_atts:
            for d in active_defs:
                for a in active_atts:
                    if np.linalg.norm(d.pos_vec - a.pos_vec) < SimConfig.DEF_KILL_R:
                        d.alive = a.alive = False
                        self.log_data['events'].append({'t': self.t, 'type': 'INTERCEPTION', 'def': d.cfg.uav_id, 'att': a.cfg.uav_id, 'pos': d.pos_vec.tolist()})
                        print(f"\n[t={self.t:.2f}] INTERCEPTION! {d.cfg.uav_id} destroyed {a.cfg.uav_id}")

    def _phase_logging(self):
        self.log_data['time'].append(self.t)
        self.log_data['ground_station'].append({'alive': self.gs.alive})
        
        for a in self.attackers:
            self.log_data['attackers'][a.cfg.uav_id].append({
                'alive': a.alive, 'state': a.model.state.copy(), 'control':[0,0,0]
            })
        for d in self.defenders:
            self.log_data['defenders'][d.cfg.uav_id].append({
                'alive': d.alive, 'state': d.model.state.copy(), 'target_id': d.target_id
            })

    def _save_results(self, start_time: float):
        elapsed = time.time() - start_time
        print(f"\nSimulation Finished in {elapsed:.2f}s (Real-time factor: {SimConfig.SIM_DURATION/elapsed:.2f}x)")
        with open(SimConfig.SAVE_PATH, 'wb') as f:
            pickle.dump(self.log_data, f)
        print(f"Data saved to {SimConfig.SAVE_PATH}. Done.\n")


# 场景初始化
def initialize_scenario():
    print(f"Initializing Scenario: Attacker[{SimConfig.ATTACKER_FORMATION_LINE}], Defender[{SimConfig.DEFENDER_FORMATION_RING}]...")
    
    gs_pos = np.array([0, 0, 120])
    ground_station = GroundStation(gs_pos=gs_pos, dete_radius=4000.0, comm_radius=4000.0)

    attackers = []
    num_a = 18
    for i in range(num_a):
        target_angle = np.random.uniform(0, 2 * np.pi)
        target_r = SimConfig.TARGET_REGION_LEN * np.sqrt(np.random.uniform(0, 1))
        target_pos = np.array([gs_pos[0] + target_r * np.cos(target_angle), gs_pos[1] + target_r * np.sin(target_angle), 60.0])
        
        # 模式: 一字长蛇阵
        init_pos = np.array([-5500, -4500 + i * 500, 4000.0])
        init_heading = 0.0
        
        cfg = UAVConfig(f"attacker_{i:02d}", 'attacker', init_pos, 40.0, init_heading, 
                        SimConfig.ATT_COMM_R, SimConfig.ATT_DETE_R, SimConfig.ATT_KILL_R)
        attackers.append(AttackerUAV(cfg, target_pos))

    defenders = []
    num_d = 18
    for i in range(num_d):
        # 模式: 环形巡防部署
        angle = (2 * np.pi / num_d) * i
        radius = 3500.0
        init_pos = np.array([gs_pos[0] + radius * np.cos(angle), gs_pos[1] + radius * np.sin(angle), 300.0])
        
        cfg = UAVConfig(f"defender_{i:02d}", 'defender', init_pos, 40.0, angle + np.pi / 2, 
                        SimConfig.DEF_COMM_R, SimConfig.DEF_DETE_R, SimConfig.DEF_KILL_R)
        defenders.append(DefenderUAV(cfg))

    return ground_station, attackers, defenders

if __name__ == "__main__":
    gs, attackers, defenders = initialize_scenario()
    engine = SimulationEngine(gs, attackers, defenders)
    engine.run()