# pursuit_evasion_main.py

import copy
import numpy as np
from scipy.interpolate import splprep, splev

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation  # 导入动画模块

from uav_model_6 import FixedWingUAV
from pid_controller_6 import UAVTracker
from taj_optimizer import SCPTrajectoryOptimizer
from dcscp_taj_optimizer import DCSCPOptimizer

from maneuver_a import ManeuverAction


# --- 逃跑者轨迹定义 ---
def get_figure_eight_trajectory(t, scale_x=80.0, scale_y=80.0, omega=0.15, v_z=0.01):
    x_d = scale_x * np.sin(omega * t)
    y_d = scale_y * np.sin(2 * omega * t)
    z_d = 20 + v_z * t
    pos_d = np.array([x_d, y_d, z_d])

    x_dot_d = scale_x * omega * np.cos(omega * t)
    y_dot_d = 2 * scale_y * omega * np.cos(2 * omega * t)
    z_dot_d = v_z
    vel_vec_d = np.array([x_dot_d, y_dot_d, z_dot_d])

    vel_d = np.linalg.norm(vel_vec_d)
    psi_d = np.arctan2(y_dot_d, x_dot_d)
    horizontal_vel = np.linalg.norm([x_dot_d, y_dot_d])
    theta_d = np.arctan2(z_dot_d, horizontal_vel)
    
    return {'pos': pos_d, 'vel_vec': vel_vec_d, 'vel': vel_d, 'psi': psi_d, 'theta': theta_d}


def get_rotation_matrix(phi, theta, psi):
    """
    根据欧拉角（滚转、俯仰、偏航）计算从机体坐标系到世界坐标系的旋转矩阵。
    采用标准的 Z-Y-X (偏航-俯仰-滚转) 旋转顺序。
    """
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    
    # 绕X轴的旋转矩阵 (滚转)
    R_x = np.array([[1, 0, 0], [0, c_phi, -s_phi], [0, s_phi, c_phi]])
    # 绕Y轴的旋转矩阵 (俯仰)
    R_y = np.array([[c_th, 0, s_th], [0, 1, 0], [-s_th, 0, c_th]])
    # 绕Z轴的旋转矩阵 (偏航)
    R_z = np.array([[c_psi, -s_psi, 0], [s_psi, c_psi, 0], [0, 0, 1]])
    
    # 组合旋转: R = R_z * R_y * R_x
    R = R_z @ R_y @ R_x
    return R


# --- 主仿真 ---
if __name__ == "__main__":
    # --- 仿真设置 ---
    T_total = 50.0
    dt = 0.05
    time_steps = np.arange(0, T_total, dt)

    # --- 初始化无人机和控制器 ---
    # 逃跑者
    evader_uav = FixedWingUAV(C_l=1.0, C_d=0.016, K=0.008, a_max=16.0)
    evader_controller = UAVTracker(evader_uav)
    
    # 追逐者 (性能更强)
    pursuer_uav = FixedWingUAV(C_l=1.0, C_d=0.016, K=0.008, a_max=16.0)
    # --- 初始化状态 ---
    evader_start_state = get_figure_eight_trajectory(0)
    evader_uav.state = np.array([
        evader_start_state['pos'][0], evader_start_state['pos'][1], evader_start_state['pos'][2],
        evader_start_state['vel'], evader_start_state['theta'], evader_start_state['psi'], 0.0, 0.0
    ])
    
    pursuer_uav.state = np.array([2000.0, 2000.0, 800.0, 35.0, 0.006, 0.015, 0.0, 0.0])
    
    # SCP 进攻方优化器参数
    MA_A_CONSTRAINTS = {
        'v_min': 10.0, 'h_min': 20.0, 'v_max': 80.0, 'a_max': 16.0,
        'theta_dot_limit': np.pi/4, 'psi_dot_limit': np.pi/4
    }
    MA_A_WEIGHTS = {
        'w_energy': 8.0, 'w_smooth': 400.0, 'w_progress': 2.0, 'w_threat': 25,
        'w_att': 0.6, 'w_rep': 0.6,
        'w_vb': 3.0, 'w_hb': 3.0,
        'd_max': 1200.0,
        'd_min': 200.0,    # 爆炸范围 + 移动速度 * 规划时间
    }
    # SCP 防御方优化器参数
    MA_D_CONSTRAINTS = {
        'v_min': 10.0, 'h_min': 20.0, 'v_max': 80.0, 'a_max': 16.0,
        'theta_dot_limit': np.pi/4, 'psi_dot_limit': np.pi/4
    }
    MA_D_WEIGHTS = {
        'w_energy': 8.0, 'w_smooth': 400.0, 'w_progress': 2.0,
        'w_att': 0.6, 'w_rep': 0.6,
        'w_vb': 3.0, 'w_hb': 3.0,
        'd_max': 1200.0,
        'd_min': 200.0,    # 爆炸范围 + 移动速度 * 规划时间
    }
    # library = ManeuverLibrary()
    actionslib = ManeuverAction(MA_A_CONSTRAINTS, MA_A_WEIGHTS, planning_horizon=1.0, dt=dt)
    
    T_replan = 1.0  # 每2秒重新规划一次轨迹
    planning_horizon = 3.0 # 向未来规划2秒
    last_replan_time = -T_replan - 0.1

    # --- 数据记录 ---
    history = {'pursuer': [], 'evader': []}
    planned_trajectories = [] # 新增：记录每次规划的轨迹

    # --- 仿真主循环 ---
    print("Running simulation...")
    u_pursuer = np.zeros(3)
    for t in time_steps:
        # 1. 逃跑者运动
        desired_state_evader = get_figure_eight_trajectory(t)
        u_evader = evader_controller.calculate_control_input(desired_state_evader, dt)
        evader_uav.update(u_evader, dt)
        
        # 2. 追逐者轨迹规划
        if t - last_replan_time >= T_replan:
            print(f"Time {t:.1f}s: Re-planning pursuer trajectory...")
            enemy_states = [{
                'pos_vec': np.array([500, 500.0, 150.0]),
                'vel_vec': np.array([0.0, 0.0, 0.0])
            }]
            target_pos_v = np.array([0.0, 0.0, 200.0]) + 0 * np.array([-5.0, -5.0, -3.0])
            best_m = actionslib.select_best_maneuver(pursuer_uav, pursuer_uav.state, 
                                                     target_pos_v, np.array([0.0, 0.0, 0.0]), None)
            
            last_replan_time = t
            
        # 3. 追逐者运动
        u_pursuer = actionslib.get_control_input(best_m, pursuer_uav.state)
        pursuer_uav.update(u_pursuer, dt)

        # 4. 记录数据
        history['evader'].append(np.copy(evader_uav.state))
        history['pursuer'].append(np.copy(pursuer_uav.state))
        
        # 记录当前帧的规划轨迹数据
        num_viz_points = 60
        t_fine = np.linspace(0, planning_horizon, num_viz_points)
        # planned_points = scp_optimizer1.spline_pos(t_fine).T  # 插值获取
        # planned_velocities = scp_optimizer1.spline_vel(t_fine).T # 插值获取
        planned_points = np.array([[1], [1], [1]])
        planned_velocities = []
        # planned_points = scp_optimizer2.spline_pos(t_fine).T
        # planned_velocities = scp_optimizer2.spline_vel(t_fine).T
        planned_speeds = np.linalg.norm(planned_velocities, axis=0)
        planned_trajectories.append({
            'points': planned_points,
            'speeds': planned_speeds
        })
        

    print("Simulation finished. Now creating animation...")

    # --- Matplotlib绘图设置 ---
    fig = plt.figure(figsize=(22, 12))
    gs = fig.add_gridspec(3, 4)

    # 3D轨迹图
    ax_3d = fig.add_subplot(gs[:, 0:2], projection='3d')
    line_evader, = ax_3d.plot([], [], [], 'r-', label='Evader')
    line_pursuer, = ax_3d.plot([], [], [], 'b-', label='Pursuer')
    point_evader, = ax_3d.plot([], [], [], 'ro', markersize=3)
    point_pursuer, = ax_3d.plot([], [], [], 'bo', markersize=3)
    scatter_planned = ax_3d.scatter([], [], [], c=[], cmap='viridis', s=10, label='Planned Trajectory (Speed)')
    norm = mcolors.Normalize(vmin=MA_D_CONSTRAINTS['v_min'], vmax=MA_D_CONSTRAINTS['v_max'])
    mappable = cm.ScalarMappable(norm=norm, cmap='viridis')
    cbar = fig.colorbar(mappable, ax=ax_3d, shrink=0.6, aspect=20, pad=0.1)
    cbar.set_label('Planned Speed (m/s)')
    ax_3d.set_title('3D Trajectory Pursuit')
    ax_3d.set_xlabel('X (m)'); ax_3d.set_ylabel('Y (m)'); ax_3d.set_zlabel('Z (m)')
    ax_3d.set_xlim([-400, 2300]); ax_3d.set_ylim([-400, 2300]); ax_3d.set_zlim([-40, 800])
    line_pursuer_x_3d, = ax_3d.plot([], [], [], color="#863333", linewidth=1.5)
    line_pursuer_y_3d, = ax_3d.plot([], [], [], color='#00a900', linewidth=1.5)
    line_pursuer_z_3d, = ax_3d.plot([], [], [], color='#0000cc', linewidth=1.5)
    ax_3d.legend()
    
    # --- 2D曲线图 ---
    ax_xy = fig.add_subplot(gs[0, 2])
    ax_z = fig.add_subplot(gs[0, 3])
    ax_vel = fig.add_subplot(gs[1, 2]) 
    ax_pitch = fig.add_subplot(gs[1, 3])
    ax_yaw = fig.add_subplot(gs[2, 2])
    ax_roll_aoa = fig.add_subplot(gs[2, 3])
    axes_2d = [ax_xy, ax_z, ax_vel, ax_pitch, ax_yaw, ax_roll_aoa]
    line_evader_xy, = ax_xy.plot([], [], 'r-', label='Evader')
    line_pursuer_xy, = ax_xy.plot([], [], 'b-', label='Pursuer')
    line_evader_z, = ax_z.plot([], [], 'r-', label='Evader')
    line_pursuer_z, = ax_z.plot([], [], 'b-', label='Pursuer')
    line_evader_vel, = ax_vel.plot([], [], 'r-', label='Evader')
    line_pursuer_vel, = ax_vel.plot([], [], 'b-', label='Pursuer')
    line_evader_pitch, = ax_pitch.plot([], [], 'r-', label='Evader')
    line_pursuer_pitch, = ax_pitch.plot([], [], 'b-', label='Pursuer')
    line_evader_yaw, = ax_yaw.plot([], [], 'r-', label='Evader')
    line_pursuer_yaw, = ax_yaw.plot([], [], 'b-', label='Pursuer')
    line_evader_roll, = ax_roll_aoa.plot([], [], 'r-', label='Evader Roll')
    line_pursuer_roll, = ax_roll_aoa.plot([], [], 'b-', label='Pursuer Roll')
    line_evader_aoa, = ax_roll_aoa.plot([], [], 'r:', label='Evader AoA')
    line_pursuer_aoa, = ax_roll_aoa.plot([], [], 'b:', label='Pursuer AoA')
    ax_xy.set_title('X-Y Position'); ax_xy.set_xlabel('X (m)'); ax_xy.set_ylabel('Y (m)')
    ax_z.set_title('Z Position'); ax_z.set_ylabel('Z (m)')
    ax_vel.set_title('Speed'); ax_vel.set_ylabel('Speed (m/s)')
    ax_pitch.set_title('Pitch'); ax_pitch.set_ylabel('Angle (deg)')
    ax_yaw.set_title('Yaw'); ax_yaw.set_ylabel('Angle (deg)')
    ax_roll_aoa.set_title('Roll & Angle of Attack'); ax_roll_aoa.set_ylabel('Angle (deg)')
    for ax in axes_2d:
        ax.legend()
        ax.grid(True)
    fig.tight_layout()

    # --- 动画更新函数 ---
    # `frame_interval` 控制动画中每帧对应于仿真数据的步数。
    # 例如，值为 50 意味着每 50*dt = 0.5s 的仿真时间绘制一帧。
    frame_interval = 10
    
    def update(frame):
        # 计算当前帧在 history 数组中的索引
        idx = frame * frame_interval
        
        evader_hist = np.array(history['evader'])[:idx+1]
        pursuer_hist = np.array(history['pursuer'])[:idx+1]
        time_hist = time_steps[:idx+1]
        
        # 更新3D图
        line_evader.set_data_3d(evader_hist[:, 0], evader_hist[:, 1], evader_hist[:, 2])
        line_pursuer.set_data_3d(pursuer_hist[:, 0], pursuer_hist[:, 1], pursuer_hist[:, 2])
        point_evader.set_data_3d([evader_hist[-1, 0]], [evader_hist[-1, 1]], [evader_hist[-1, 2]])
        point_pursuer.set_data_3d([pursuer_hist[-1, 0]], [pursuer_hist[-1, 1]], [pursuer_hist[-1, 2]])

        # 更新规划轨迹
        planned_data = planned_trajectories[idx]
        if planned_data:
            scatter_planned._offsets3d = (planned_data['points'][0, :], planned_data['points'][1, :], planned_data['points'][2, :])
            scatter_planned.set_array(planned_data['speeds'])
            scatter_planned.set_norm(norm)

        # 更新追逐者姿态
        axis_length = 14.0
        pursuer_latest_state = pursuer_hist[-1]
        p_pos = pursuer_latest_state[0:3]
        p_theta, p_psi, p_phi = pursuer_latest_state[4], pursuer_latest_state[5], pursuer_latest_state[6]
        R = get_rotation_matrix(p_phi, p_theta, p_psi)
        x_axis_body, y_axis_body, z_axis_body = R[:, 0], R[:, 1], R[:, 2]
        x_line_data = np.vstack([p_pos, p_pos + axis_length * x_axis_body]).T
        y_line_data = np.vstack([p_pos, p_pos + axis_length * y_axis_body]).T
        z_line_data = np.vstack([p_pos, p_pos + axis_length * z_axis_body]).T
        line_pursuer_x_3d.set_data_3d(x_line_data[0,:], x_line_data[1,:], x_line_data[2,:])
        line_pursuer_y_3d.set_data_3d(y_line_data[0,:], y_line_data[1,:], y_line_data[2,:])
        line_pursuer_z_3d.set_data_3d(z_line_data[0,:], z_line_data[1,:], z_line_data[2,:])

        # 更新2D图
        line_evader_xy.set_data(evader_hist[:, 0], evader_hist[:, 1])
        line_pursuer_xy.set_data(pursuer_hist[:, 0], pursuer_hist[:, 1])
        line_evader_z.set_data(time_hist, evader_hist[:, 2])
        line_pursuer_z.set_data(time_hist, pursuer_hist[:, 2])
        line_evader_vel.set_data(time_hist, evader_hist[:, 3])
        line_pursuer_vel.set_data(time_hist, pursuer_hist[:, 3])
        line_evader_pitch.set_data(time_hist, np.rad2deg(evader_hist[:, 4]))
        line_pursuer_pitch.set_data(time_hist, np.rad2deg(pursuer_hist[:, 4]))
        line_evader_yaw.set_data(time_hist, np.rad2deg(evader_hist[:, 5]))
        line_pursuer_yaw.set_data(time_hist, np.rad2deg(pursuer_hist[:, 5]))
        line_evader_roll.set_data(time_hist, np.rad2deg(evader_hist[:, 6]))
        line_pursuer_roll.set_data(time_hist, np.rad2deg(pursuer_hist[:, 6]))
        line_evader_aoa.set_data(time_hist, np.rad2deg(evader_hist[:, 7]))
        line_pursuer_aoa.set_data(time_hist, np.rad2deg(pursuer_hist[:, 7]))
        
        for ax in axes_2d:
            ax.relim()
            ax.autoscale_view()
        
        # 在标题中显示当前仿真时间
        fig.suptitle(f'Pursuit-Evasion Simulation: Time {time_hist[-1]:.2f}s')

        return (line_evader, line_pursuer, point_evader, point_pursuer, scatter_planned,
                line_pursuer_x_3d, line_pursuer_y_3d, line_pursuer_z_3d,
                line_evader_xy, line_pursuer_xy, line_evader_z, line_pursuer_z,
                line_evader_vel, line_pursuer_vel, line_evader_pitch, line_pursuer_pitch,
                line_evader_yaw, line_pursuer_yaw, line_evader_roll, line_pursuer_roll,
                line_evader_aoa, line_pursuer_aoa)

    # --- 创建并保存动画 ---
    # 计算总帧数
    total_frames = len(history['evader']) // frame_interval
    
    # 创建动画对象
    ani = animation.FuncAnimation(fig, update, frames=total_frames, blit=False)
    
    # 保存为GIF
    # fps (Frames Per Second): 控制GIF的播放速率。
    # 例如，fps=15 表示每秒播放15帧。
    # 仿真总时长 100s, 总帧数 200, 如果 fps=20, GIF时长为 200/20 = 10s
    gif_fps = 10
    print(f"Saving animation to GIF with {gif_fps} FPS... This may take a while.")
    ani.save('pursuit_evasion.gif', writer='pillow', fps=gif_fps)
    print("GIF saved successfully!")

    # 如果你还想在屏幕上显示动画，可以取消下面这行的注释
    # plt.show()