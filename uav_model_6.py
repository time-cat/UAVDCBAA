# uav_model.py

import numpy as np

class FixedWingUAV:
    """
    一个用于模拟固定翼无人机质点动力学模型的Python类。

    该模型包含8个状态变量和3个控制输入。
    状态向量 (state):
        x[0]: x      - 地面坐标系中的x轴位置 (m)
        x[1]: y      - 地面坐标系中的y轴位置 (m)
        x[2]: z      - 地面坐标系中的z轴位置 (m)
        x[3]: v      - 空速 (m/s)
        x[4]: theta  - 俯仰角 (rad)
        x[5]: psi    - 偏航角 (rad)

    控制向量 (control input):
        u[0]: a         - 沿速度方向的加速度 (m/s^2)，代表推力作用
        u[1]: theta_dot - 俯仰角速率 (rad/s)
        u[2]: psi_dot   - 偏航角变化率 (rad/s)
    """

    def __init__(self, g=9.81, rho=0.0024, a_max=20):
        """
        初始化无人机模型的物理参数。
        """        
        self.g = g
        self.rho = rho
        self.a_max = a_max

        # --- 初始状态 ---
        # 状态向量 [x, y, z, v, theta, psi]
        self.state = np.zeros(6)
        # 为了防止数值问题，设置一个很小的数
        self.epsilon = 1e-8

    def dynamics(self, state, u):
        """
        计算给定状态和控制输入下的状态导数 (dx/dt)。

        这是模型的核心，即非线性方程 dot{x} = f(x, u)。

        参数:
            state (np.ndarray): 当前的6维状态向量。
            u (np.ndarray): 当前的3维控制输入向量。

        返回:
            np.ndarray: 6维的状态导数向量。
        """
        # --- 1. 解构状态和控制向量，提高可读性 ---
        pos_x, pos_y, pos_z, v, theta, psi = state
        a, theta_dot, psi_dot = u

        # --- 3. 计算状态导数 ---
        # 位置导数
        x_dot = v * np.cos(theta) * np.cos(psi)
        y_dot = v * np.cos(theta) * np.sin(psi)
        z_dot = v * np.sin(theta)

        v_dot = a - self.g * np.sin(theta) - self.rho * (v ** 2)

        # --- 4. 组合成状态导数向量 ---
        state_dot = np.array([
            x_dot, y_dot, z_dot, v_dot, theta_dot, psi_dot
        ])

        return state_dot

    def update(self, u, dt):
        """
        使用简单的欧拉积分法，根据控制输入 u 更新无人机状态。

        参数:
            u (np.ndarray): 3维控制输入向量。
            dt (float): 仿真步长时间 (s)。
        """
        # 计算当前状态的导数
        u[0] = np.clip(u[0], 0, self.a_max) # 限制加速度
        u[1] = np.clip(u[1], -np.pi/4, np.pi/4) # 限制俯仰角速率
        u[2] = np.clip(u[2], -np.pi/3, np.pi/3) # 限制偏航角速率

        state_dot = self.dynamics(self.state, u)
        
        # 使用欧拉法更新状态
        self.state += state_dot * dt
        
        # 对角度进行 wrap-around 处理，防止无限增大
        self.state[4] = (self.state[4] + np.pi) % (2 * np.pi) - np.pi  # 航迹角 wrap to [-pi, pi]
        self.state[5] = (self.state[5] + np.pi) % (2 * np.pi) - np.pi  # 航向角 wrap to [-pi, pi]
        
