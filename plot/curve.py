import numpy as np
import pickle
from scipy.interpolate import splprep, splev

def generate_cinematic_trajectories():
    print("Generating cinematic fixed-wing trajectories...")
    
    dt = 0.1
    t_end = 120.0
    times = np.arange(0, t_end + dt, dt)
    n_steps = len(times)
    
    # ==========================================
    # 1. 设计基础航线 (Leader Defender)
    # ==========================================
    # 3D 空间利萨茹曲线 (Lissajous)
    w_x, w_y, w_z = 0.05, 0.025, 0.06 
    
    x_base = 1200 * np.sin(w_x * times)
    y_base = 1200 * np.sin(w_y * times) * np.cos(w_y * times) * 2
    z_base = 800 + 250 * np.sin(w_z * times)
    
    # 辅助函数：根据 XYZ 序列计算物理姿态
    def calc_kinematics(x, y, z):
        vx = np.gradient(x, dt)
        vy = np.gradient(y, dt)
        vz = np.gradient(z, dt)
        v_xy = np.sqrt(vx**2 + vy**2)
        
        # 偏航角 Yaw (指向速度方向)
        psi = np.arctan2(vy, vx)
        # 俯仰角 Pitch
        theta = np.arctan2(vz, v_xy)
        
        # 滚转角 Roll (Bank-to-turn 物理模拟)
        psi_unwrap = np.unwrap(psi)
        yaw_rate = np.gradient(psi_unwrap, dt)
        g = 9.81
        phi = np.arctan(v_xy * yaw_rate / g) * 1.5 # 增强侧倾视觉效果
        
        # 计算切向/法向向量（用于编队偏移）
        T = np.vstack([vx, vy, vz]).T
        T = T / np.linalg.norm(T, axis=1)[:, np.newaxis]
        Z_up = np.tile([0, 0, 1], (n_steps, 1))
        R = np.cross(T, Z_up)
        R = R / np.linalg.norm(R, axis=1)[:, np.newaxis]
        U = np.cross(R, T)
        
        return x, y, z, theta, psi, phi, T, R, U

    def pack_state(x, y, z, theta, psi, phi):
        data = []
        for i in range(n_steps):
            st = np.zeros(7)
            st[0:3] = [x[i], y[i], z[i]]
            st[4] = theta[i] # Pitch
            st[5] = psi[i]   # Yaw
            st[6] = phi[i]   # Roll
            data.append({'alive': True, 'state': st})
        return data

    # 2. 生成防守方编队 (3架)
    x_L, y_L, z_L, th_L, psi_L, phi_L, T, R, U = calc_kinematics(x_base, y_base, z_base)
    
    defenders = {}
    defenders['def_1'] = pack_state(x_L, y_L, z_L, th_L, psi_L, phi_L)
    
    # 右僚机偏移
    offset_R = -25 * T + 35 * R - 10 * U
    x_R, y_R, z_R = x_L + offset_R[:,0], y_L + offset_R[:,1], z_L + offset_R[:,2]
    _, _, _, th_R, psi_R, phi_R, _, _, _ = calc_kinematics(x_R, y_R, z_R)
    defenders['def_2'] = pack_state(x_R, y_R, z_R, th_R, psi_R, phi_R)
    
    # 左僚机偏移
    offset_L = -25 * T - 35 * R - 10 * U
    x_L2, y_L2, z_L2 = x_L + offset_L[:,0], y_L + offset_L[:,1], z_L + offset_L[:,2]
    _, _, _, th_L2, psi_L2, phi_L2, _, _, _ = calc_kinematics(x_L2, y_L2, z_L2)
    defenders['def_3'] = pack_state(x_L2, y_L2, z_L2, th_L2, psi_L2, phi_L2)

    # 3. 生成进攻方追逐轨迹 (2架)
    delay_steps = int(4.0 / dt) # 晚4秒到达
    x_att_base = np.roll(x_base, delay_steps)
    y_att_base = np.roll(y_base, delay_steps)
    z_att_base = np.roll(z_base, delay_steps) - 40 # 稍低一些
    
    # 修复 roll 导致的循环位移边缘
    x_att_base[:delay_steps] = x_base[0] - np.arange(delay_steps, 0, -1) * (x_base[1]-x_base[0])
    y_att_base[:delay_steps] = y_base[0] - np.arange(delay_steps, 0, -1) * (y_base[1]-y_base[0])
    
    x_A, y_A, z_A, th_A, psi_A, phi_A, TA, RA, UA = calc_kinematics(x_att_base, y_att_base, z_att_base)
    
    attackers = {}
    attackers['att_1'] = pack_state(x_A, y_A, z_A, th_A, psi_A, phi_A)
    
    # 进攻僚机
    off_A2 = -40 * TA - 50 * RA + 15 * UA
    x_A2, y_A2, z_A2 = x_A + off_A2[:,0], y_A + off_A2[:,1], z_A + off_A2[:,2]
    _, _, _, th_A2, psi_A2, phi_A2, _, _, _ = calc_kinematics(x_A2, y_A2, z_A2)
    attackers['att_2'] = pack_state(x_A2, y_A2, z_A2, th_A2, psi_A2, phi_A2)

    # ==========================================
    # 4. 封装并保存 (修复之前的 SyntaxError)
    # ==========================================
    log_data = {
        'time': times.tolist(),
        'config': {'dt': dt},
        'attackers': attackers,
        'defenders': defenders,
        'events': [] # 保持数据结构完整
    }
    
    save_path = "simulation_data_beautiful.pkl"
    with open(save_path, 'wb') as f:
        pickle.dump(log_data, f)
    
    print(f"Success! Beautiful trajectory saved to: {save_path}")

if __name__ == '__main__':
    generate_cinematic_trajectories()