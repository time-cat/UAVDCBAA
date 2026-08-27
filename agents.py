import re
import time
import copy
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any

# 导入外部模块
from uav_model_6 import FixedWingUAV
from pid_controller_6 import UAVTracker  # 控制器
from maneuver_a import AManeuverAction   # 进攻无人机规划器
from maneuver_d import DManeuverAction   # 防御无人机规划器

# ==========================================
# 1. 数据结构 (Data Structures)
# ==========================================

@dataclass
class UAVConfig:
    """无人机配置参数类"""
    uav_id: str
    role: str             # 'attacker' or 'defender'
    init_pos: np.ndarray  #[x, y, z]
    init_vel: float       # speed m/s
    init_heading: float   # rad
    comm_radius: float = 2000.0   
    dete_radius: float = 2000.0   
    kill_radius: float = 40.0     

@dataclass
class ObjState:
    """对象状态类（用于感知和通信仿真）"""
    id: str
    role: str
    alive: bool
    pos_vec: np.ndarray   # [x, y, z]
    vel_vec: np.ndarray   # [vx, vy, vz]

@dataclass
class TrackInfo:
    """态势表项：单个目标/友军的态势信息"""
    agent_id: str
    role: str
    pos_vec: np.ndarray   # [x, y, z]
    vel_vec: np.ndarray   # [vx, vy, vz]
    timestamp: float


# ==========================================
# 2. 态势与通信管理 (Situation Management)
# ==========================================

class SituationTable:
    """态势表：管理态势表项并支持更新、合并和过期清理"""
    def __init__(self, timeout: float = 6.0):
        self._tracks: Dict[str, TrackInfo] = {}
        self.timeout = timeout

    def update(self, track: TrackInfo) -> None:
        """更新单条记录以保留最新信息"""
        existing = self._tracks.get(track.agent_id)
        if not existing or track.timestamp >= existing.timestamp:
            self._tracks[track.agent_id] = track

    def merge(self, other_table: 'SituationTable') -> None:
        """合并另一个态势表"""
        for tid, track in other_table._tracks.items():
            self.update(track)

    def cleanup(self, current_time: float) -> None:
        """清除过期信息"""
        expired_ids =[
            tid for tid, track in self._tracks.items() 
            if (current_time - track.timestamp) > self.timeout
        ]
        for tid in expired_ids:
            del self._tracks[tid]

    def get_enemies(self, my_role: str) -> List[TrackInfo]:
        return[t for t in self._tracks.values() if t.role != my_role]
    
    def get_friends(self, my_role: str) -> List[TrackInfo]:
        return[t for t in self._tracks.values() if t.role == my_role]


# ==========================================
# 3. 实体基类 (Base Entities)
# ==========================================

class BaseUAV:
    """无人机基类：封装动力学、控制器和规划器的通用逻辑"""
    def __init__(self, config: UAVConfig, fwmodel, uav_controller, maneuver_action,
                decision_freq: float, planning_freq: float):
        self.cfg = config
        self.alive = True
        
        # 物理与控制模型
        self.model = fwmodel
        self.uav_controller = uav_controller
        self.maneuver_action = maneuver_action
        self.situation_map = SituationTable(timeout=6.0)

        # 调度参数
        self.decision_freq = decision_freq
        self.planning_freq = planning_freq
        self.next_decision_time = -1.0 / self.decision_freq
        self.next_planning_time = -1.0 / self.planning_freq
        
        self.last_decision = (None, None)
        
        self.u_best = None
        self.target_id: Optional[str] = None

    @property
    def pos_vec(self) -> np.ndarray:
        return self.model.state[0:3]
    
    @property
    def vel_vec(self) -> np.ndarray:
        v, theta, psi = self.model.state[3], self.model.state[4], self.model.state[5]
        vel_vec = np.array([
            v * np.cos(theta) * np.cos(psi),
            v * np.cos(theta) * np.sin(psi),
            v * np.sin(theta)
        ])
        return vel_vec

    def get_state(self) -> ObjState:
        return ObjState(
            id=self.cfg.uav_id, role=self.cfg.role, alive=self.alive,
            pos_vec=self.pos_vec.copy(), vel_vec=self.vel_vec.copy()
        )

    def step(self, t: float, dt: float) -> None:
        if not self.alive:
            return

        # 1. 决策层 (低频)
        if t >= self.next_decision_time:
            start_time = time.perf_counter()
            self.last_decision = self._make_decision(t)
            end_time = time.perf_counter()
            print(f"[{self.cfg.uav_id}] | _make_decision 耗时: {((end_time - start_time) * 1000.0):.3f} ms")
            self.next_decision_time = t + (1.0 / self.decision_freq) * np.random.uniform(0.6, 1.4)

        # 2. 规划层 (中频)
        friends = self.situation_map.get_friends(self.cfg.role)
        enemies = self.situation_map.get_enemies(self.cfg.role)
        if t >= self.next_planning_time:
            target_pos, target_vel = self.last_decision
            if (target_pos is not None) and (target_vel is not None) and (self.maneuver_action is not None):
                self.u_best = self.maneuver_action.select_best_action(
                    self.model, self.model.state, target_pos, target_vel, enemies
                )
            self.next_planning_time = t + (1.0 / self.planning_freq) * np.random.uniform(0.6, 1.4)
        
        # 3. 控制层 (高频)
        u_cmd = np.zeros(3)
        if (self.maneuver_action is not None) and (self.u_best is not None):
            u_cmd = np.array(self.u_best)
        else:
            u_cmd = self.uav_controller.calculate_control_input(self.last_decision, dt)

        self.model.update(u_cmd, dt)
    
    def _make_decision(self, t: float):
        raise NotImplementedError("Subclasses must implement _make_decision")

    def perceive(self, observed_objstate: List[ObjState], t: float) -> None:
        if not self.alive: return
        for obj in observed_objstate:
            if not obj.alive or obj.id == self.cfg.uav_id or obj.id == "defender_gs": continue
            if np.linalg.norm(obj.pos_vec - self.pos_vec) <= self.cfg.dete_radius:
                track = TrackInfo(agent_id=obj.id, role=obj.role, 
                        pos_vec=obj.pos_vec, vel_vec=obj.vel_vec, timestamp=t)
                self.situation_map.update(track)
        self.situation_map.cleanup(t)

    def receive_messages(self, messages: List[dict]) -> None:
        pass

    def generate_message(self, t: float) -> Optional[dict]:
        pass


# ==========================================
# 4. 派生实体 (Attackers, Defenders, GS)
# ==========================================

class AttackerUAV(BaseUAV):
    """进攻无人机：目标为冲向地面站并规避拦截"""
    def __init__(self, config: UAVConfig, target_pos: np.ndarray):
        fwmodel = FixedWingUAV(rho=0.00243)
        fwmodel.state[0:3] = config.init_pos
        fwmodel.state[3] = config.init_vel
        fwmodel.state[5] = config.init_heading
        
        super().__init__(
            config, fwmodel, UAVTracker(fwmodel), AManeuverAction(),
            decision_freq=2.0, planning_freq=0.8
        )
        self.target_pos = target_pos
        
    def _make_decision(self, t: float):
        return self.target_pos, np.zeros(3)

    def receive_messages(self, messages: List[dict]) -> None:
        pass

    def generate_message(self, t: float) -> Optional[dict]:
        pass


class DefenderUAV(BaseUAV):
    """防御无人机：分布式协同拦截"""
    def __init__(self, config: UAVConfig, algo_type: str = 'cbaa'):
        fwmodel = FixedWingUAV(rho=0.002)
        fwmodel.state[0:3] = config.init_pos
        fwmodel.state[3] = config.init_vel
        fwmodel.state[5] = config.init_heading
        
        super().__init__(
            config, fwmodel, UAVTracker(fwmodel), None,
            decision_freq=2.0, planning_freq=0.8
        )

        self.algo_type = algo_type
        from decision_maker import RandomDecisionMaker, GreedyDecisionMaker, CBAADecisionMaker, DDFODecisionMaker
        decision_makers = {
            'random': RandomDecisionMaker, 'greedy': GreedyDecisionMaker,
            'cbaa': CBAADecisionMaker, 'ddfo': DDFODecisionMaker
        }
        self.decision_maker = decision_makers[algo_type](self.cfg)

    def _get_standby(self, t: float):
        # 1. 提取 ID 数字
        match = re.search(r'(\d+)', self.cfg.uav_id)
        uav_idx = int(match.group(1))
        # 2. 定义层级配置 (每层无人机数量, 对应高度)
        layer_configs = [
            {"count": 16, "height": 500.0,  "radius": 3800.0},
            {"count": 12, "height": 1500.0, "radius": 2800.0},
            {"count": 8,  "height": 2500.0, "radius": 1800.0},
            {"count": 4,  "height": 3500.0, "radius": 800.0}
        ]
        # 3. 确定当前无人机属于哪一层
        current_layer = None
        relative_idx = 0  # 在当前层中的序号
        cumulative_count = 0
        for layer in layer_configs:
            if uav_idx < (cumulative_count + layer["count"]):
                current_layer = layer
                relative_idx = uav_idx - cumulative_count
                break
            cumulative_count += layer["count"]
        # 4. 轨道参数计算 每层平均分配相位：2 * pi / 当前层总数
        phase_offset = relative_idx * (2 * np.pi / current_layer["count"])
        orbit_radius, orbit_speed, orbit_height = current_layer["radius"], 50.0, current_layer["height"]
        angle = (orbit_speed / orbit_radius) * t + phase_offset
        gs_pos = np.array([0, 0, 120]) # 地面参考点
        # 5. 生成目标位置和速度
        standby_pos = np.array([
            gs_pos[0] + orbit_radius * np.cos(angle), 
            gs_pos[1] + orbit_radius * np.sin(angle), 
            orbit_height
        ])
        standby_vel = np.array([
            -orbit_speed * np.sin(angle), 
            orbit_speed * np.cos(angle), 
            0.0
        ])
        return standby_pos, standby_vel

    # 注意态势感知通信至少比决策通信要快（一般快得多，仿真里暂设置为一样）
    def _make_decision(self, t: float):
        friends = self.situation_map.get_friends(self.cfg.role)
        enemies = self.situation_map.get_enemies(self.cfg.role)
        standby_pos, standby_vel = self._get_standby(t)
        target_id = self.decision_maker.decide(
            t, self.get_state(), friends, enemies, standby_pos
        ) # 传入（自身状态、友方态势、敌方态势、待命位置）（决策空间为选择敌方+待命）
        self.target_id = target_id
        if target_id is None:  # 进入待命状态
            return standby_pos, standby_vel
        for enemy in enemies:  # 否则从敌机中选择一个作为目标
            if enemy.agent_id == target_id:
                return enemy.pos_vec, enemy.vel_vec

    def receive_messages(self, messages: List[dict]) -> None:
        if not self.alive: return
        for mess in messages:
            if mess['sender_id'] == self.cfg.uav_id or 'defender' not in mess['sender_id']:
                continue
            if np.linalg.norm(mess['sender_pos'] - self.pos_vec) <= mess['sender_comm_r']:
                self.situation_map.merge(mess['situation_map'])
                if 'decider_mess' in mess:  # 区分地面站消息和无人机消息
                    self.decision_maker.receive(mess['decider_mess'])

    def generate_message(self, t: float) -> Optional[dict]:
        if not self.alive: return None
        my_track = TrackInfo(
            agent_id=self.cfg.uav_id, role=self.cfg.role, 
            pos_vec=self.pos_vec, vel_vec=self.vel_vec, timestamp=t
        )
        self.situation_map.update(my_track)
        return {
            'sender_id': self.cfg.uav_id, 'sender_pos': self.pos_vec.copy(), 'sender_comm_r': self.cfg.comm_radius,
            'situation_map': copy.deepcopy(self.situation_map), 'decider_mess': self.decision_maker.send()
        }


class GroundStation:
    """地面站 (C2 中心)：探测雷达范围内的敌机并广播"""
    def __init__(self, gs_pos: np.ndarray, dete_radius: float = 2000.0, comm_radius: float = 3000.0):
        self.gs_id = "defender_gs"
        self.gs_pos = np.array(gs_pos)
        self.dete_radius = dete_radius
        self.comm_radius = comm_radius
        self.alive = True
        self.role = 'defender'
        self.situation_map = SituationTable(timeout=6.0)

    @property
    def pos_vec(self) -> np.ndarray:
        return self.gs_pos

    def get_state(self) -> ObjState:
        return ObjState(
            id=self.gs_id, role=self.role, alive=self.alive,
            pos_vec=self.pos_vec.copy(), vel_vec=np.zeros(3)
        )
    
    def perceive(self, observed_obj: List[ObjState], t: float) -> None:
        if not self.alive: return
        for obj in observed_obj:
            if not obj.alive or obj.id == self.gs_id: continue
            if np.linalg.norm(obj.pos_vec - self.pos_vec) <= self.dete_radius:
                track = TrackInfo(agent_id=obj.id, role=obj.role, 
                        pos_vec=obj.pos_vec, vel_vec=obj.vel_vec, timestamp=t)
                self.situation_map.update(track)
        self.situation_map.cleanup(t)

    def receive_messages(self, messages: List[dict]) -> None:
        if not self.alive: return
        for mess in messages:
            if mess['sender_id'] == self.gs_id or 'defender' not in mess['sender_id']:
                continue
            if np.linalg.norm(mess['sender_pos'] - self.pos_vec) <= mess['sender_comm_r']:
                self.situation_map.merge(mess['situation_map'])

    def generate_message(self, t: float) -> Optional[dict]:
        if not self.alive: return None
        return {
            'sender_id': self.gs_id, 'sender_pos': self.pos_vec.copy(),
            'sender_comm_r': self.comm_radius, 'situation_map': copy.deepcopy(self.situation_map)
        }