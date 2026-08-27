# pid_controller.py

import numpy as np

class PIDController:
    def __init__(self, Kp, Ki, Kd, output_limits=(-np.inf, np.inf), integral_limits=(-np.inf, np.inf)):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.output_min, self.output_max = output_limits
        self.integral_min, self.integral_max = integral_limits
        self.integral = 0
        self.prev_error = 0
        
    def update(self, error, dt):
        self.integral += error * dt
        self.integral = np.clip(self.integral, self.integral_min, self.integral_max)
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
        self.prev_error = error
        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        output = np.clip(output, self.output_min, self.output_max)
        return output

class UAVTracker:
    """封装了完整的无人机轨迹跟踪控制器。"""
    def __init__(self, uav_model):
        self.uav = uav_model
        # 外环位置控制器
        self.pid_x = PIDController(Kp=0.8, Ki=0.0, Kd=0.0)
        self.pid_y = PIDController(Kp=0.8, Ki=0.0, Kd=0.0)
        self.pid_z = PIDController(Kp=1.2, Ki=0.0, Kd=0.0)
        # 内环姿态和速度控制器
        self.pid_v     = PIDController(Kp=2.0, Ki=0.1, Kd=0.0)
        self.pid_theta = PIDController(Kp=2.0, Ki=0.1, Kd=0.0, output_limits=(-np.pi/6, np.pi/6))
        self.pid_psi   = PIDController(Kp=2.0, Ki=0.1, Kd=0.0, output_limits=(-np.pi/4, np.pi/4))

    def calculate_control_input(self, desired_state, dt):
        """
        根据期望状态计算控制输入 u。
        
        参数:
            desired_state (dict): 包含 'pos', 'vel'。
            dt (float): 时间步长。
            
        返回:
            np.ndarray: 3维控制输入向量 u。
        """
        pos_d, vel_d = desired_state
        x, y, z, v, theta, psi = self.uav.state
        pos = self.uav.state[0:3]

        # 1. 外环: 位置误差 -> 修正速度矢量
        pos_error = pos_d - pos
        error_vel = np.array([
            self.pid_x.update(pos_error[0], dt),
            self.pid_y.update(pos_error[1], dt),
            self.pid_z.update(pos_error[2], dt)
        ])        
        norm_vel_d = np.linalg.norm(vel_d)
        norm_error_vel = np.linalg.norm(error_vel)
        max_norm = norm_vel_d * 2.5  # 限制最大修正速度为目标速度的 2.5 倍
        if norm_error_vel > max_norm:
            error_vel = (error_vel / norm_error_vel) * max_norm
        vel_d = vel_d + error_vel
        # 2. 从修正速度矢量中提取期望值
        raw_v_d = np.linalg.norm(vel_d)
        v_d = np.clip(raw_v_d, 10, 90)
        raw_theta_d = np.arctan2(vel_d[2], np.linalg.norm(vel_d[0:2]))
        theta_d = np.clip(raw_theta_d, -np.radians(45), np.radians(45))
        psi_d = np.arctan2(vel_d[1], vel_d[0])
        
        # 3. 内环: 速度和角度误差 -> 期望导数
        error_v     = v_d - v
        error_theta = np.unwrap([theta, theta_d])[1] - theta
        error_psi   = np.unwrap([psi, psi_d])[1] - psi

        a_cmd         = self.pid_v.update(error_v, dt) + self.uav.g * np.sin(theta) + self.uav.rho * v**2
        theta_dot_cmd = self.pid_theta.update(error_theta, dt)
        psi_dot_cmd   = self.pid_psi.update(error_psi, dt)

        return np.array([a_cmd, theta_dot_cmd, psi_dot_cmd])