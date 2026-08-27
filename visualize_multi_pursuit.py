import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
import itertools

def get_rotation_matrix(phi, theta, psi):
    """
    根据欧拉角（滚转、俯仰、偏航）计算从机体坐标系到世界坐标系的旋转矩阵。
    """
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    
    R_x = np.array([[1, 0, 0], [0, c_phi, -s_phi], [0, s_phi, c_phi]])
    R_y = np.array([[c_th, 0, s_th], [0, 1, 0], [-s_th, 0, c_th]])
    R_z = np.array([[c_psi, -s_psi, 0], [s_psi, c_psi, 0], [0, 0, 1]])
    
    R = R_z @ R_y @ R_x
    return R

# --- 主可视化程序 ---
if __name__ == "__main__":
    # --- 加载数据 ---
    input_filename = 'multi_pursuit_history.pkl'
    print(f"Loading simulation history from {input_filename}...")
    try:
        with open(input_filename, 'rb') as f:
            history = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Data file '{input_filename}' not found.")
        print("Please run 'multi_pursuit_main.py' first to generate the data.")
        exit()

    evader_hist = np.array(history['evader'])
    pursuers_hist_list = [np.array(p_hist) for p_hist in history['pursuers']]
    time_steps = history['time']
    NUM_PURSUERS = len(pursuers_hist_list)

    print(f"Data loaded. Found 1 evader and {NUM_PURSUERS} pursuers.")

    # --- Matplotlib绘图设置 ---
    # --- 修改: 采用新的布局逻辑 ---
    fig = plt.figure(figsize=(28, 14))
    # 创建一个1x2的主网格，右侧是左侧宽度的1.5倍
    gs_main = fig.add_gridspec(1, 2, width_ratios=[2, 3])
    
    # 左侧是3D图
    ax_3d = fig.add_subplot(gs_main[0, 0], projection='3d')
    
    # 右侧创建一个3x3的子网格用于放置2D图
    gs_right = gs_main[0, 1].subgridspec(3, 3, wspace=0.3, hspace=0.3)

    # --- 颜色设置 ---
    colors = cm.jet(np.linspace(0, 1, NUM_PURSUERS))

    # --- 3D轨迹图 (与之前相同) ---
    line_evader, = ax_3d.plot([], [], [], 'r-', label='Evader')
    point_evader, = ax_3d.plot([], [], [], 'ro', markersize=4)
    lines_pursuer, points_pursuer = [], []
    lines_pursuer_x_3d, lines_pursuer_y_3d, lines_pursuer_z_3d = [], [], []
    for i in range(NUM_PURSUERS):
        line, = ax_3d.plot([], [], [], '-', color=colors[i], label=f'Pursuer {i}')
        point, = ax_3d.plot([], [], [], 'o', color=colors[i], markersize=4)
        line_x, = ax_3d.plot([], [], [], color=colors[i], linewidth=1.5, alpha=0.8)
        line_y, = ax_3d.plot([], [], [], color=colors[i], linewidth=1.5, alpha=0.8)
        line_z, = ax_3d.plot([], [], [], color=colors[i], linewidth=1.5, alpha=0.8)
        lines_pursuer.append(line); points_pursuer.append(point)
        lines_pursuer_x_3d.append(line_x); lines_pursuer_y_3d.append(line_y); lines_pursuer_z_3d.append(line_z)
    ax_3d.set_title('3D Trajectory Pursuit'); ax_3d.set_xlabel('X (m)'); ax_3d.set_ylabel('Y (m)'); ax_3d.set_zlabel('Z (m)'); ax_3d.legend()

    # --- 2D曲线图 (重新布局到3x3网格) ---
    ax_xy = fig.add_subplot(gs_right[0, 0]); ax_z = fig.add_subplot(gs_right[0, 1]); ax_vel = fig.add_subplot(gs_right[0, 2])
    ax_pitch = fig.add_subplot(gs_right[1, 0]); ax_yaw = fig.add_subplot(gs_right[1, 1]); ax_roll = fig.add_subplot(gs_right[1, 2])
    ax_dist_evader = fig.add_subplot(gs_right[2, 0]); ax_dist_inter = fig.add_subplot(gs_right[2, 1])
    ax_aoa = fig.add_subplot(gs_right[2, 2]) # --- 新增: 攻角图位置 ---

    axes_2d = [ax_xy, ax_z, ax_vel, ax_pitch, ax_yaw, ax_roll, ax_dist_evader, ax_dist_inter, ax_aoa]

    # --- 初始化所有2D图的线对象 ---
    # 逃跑者
    line_evader_xy, = ax_xy.plot([], [], 'r-', label='Evader')
    line_evader_z, = ax_z.plot([], [], 'r-', label='Evader')
    line_evader_vel, = ax_vel.plot([], [], 'r-', label='Evader')
    line_evader_pitch, = ax_pitch.plot([], [], 'r-', label='Evader')
    line_evader_yaw, = ax_yaw.plot([], [], 'r-', label='Evader')
    line_evader_roll, = ax_roll.plot([], [], 'r-', label='Evader Roll')
    line_evader_aoa, = ax_aoa.plot([], [], 'r-', label='Evader AoA') # 新增

    # 追逐者
    lines_pursuer_xy, lines_pursuer_z, lines_pursuer_vel = [], [], []
    lines_pursuer_pitch, lines_pursuer_yaw, lines_pursuer_roll = [], [], []
    lines_dist_evader, lines_dist_inter, lines_pursuer_aoa = [], [], [] # 新增 aoa 列表
    
    for i in range(NUM_PURSUERS):
        lines_pursuer_xy.append(ax_xy.plot([], [], '-', color=colors[i], label=f'P{i}')[0])
        lines_pursuer_z.append(ax_z.plot([], [], '-', color=colors[i], label=f'P{i}')[0])
        lines_pursuer_vel.append(ax_vel.plot([], [], '-', color=colors[i], label=f'P{i}')[0])
        lines_pursuer_pitch.append(ax_pitch.plot([], [], '-', color=colors[i], label=f'P{i}')[0])
        lines_pursuer_yaw.append(ax_yaw.plot([], [], '-', color=colors[i], label=f'P{i}')[0])
        lines_pursuer_roll.append(ax_roll.plot([], [], '-', color=colors[i], label=f'P{i} Roll')[0])
        lines_dist_evader.append(ax_dist_evader.plot([], [], '-', color=colors[i], label=f'P{i} to Evader')[0])
        lines_pursuer_aoa.append(ax_aoa.plot([], [], '-', color=colors[i], label=f'P{i} AoA')[0]) # 新增

    pair_colors = cm.viridis(np.linspace(0, 1, NUM_PURSUERS * (NUM_PURSUERS - 1) // 2))
    pair_idx = 0
    for i, j in itertools.combinations(range(NUM_PURSUERS), 2):
        lines_dist_inter.append(ax_dist_inter.plot([], [], '-', color=pair_colors[pair_idx], label=f'P{i}-P{j}')[0])
        pair_idx += 1
        
    # --- 设置2D图的标题和标签 ---
    ax_xy.set_title('X-Y Position'); ax_z.set_title('Z Position vs Time'); ax_vel.set_title('Speed vs Time')
    ax_pitch.set_title('Pitch vs Time'); ax_yaw.set_title('Yaw vs Time'); ax_roll.set_title('Roll vs Time')
    ax_dist_evader.set_title('Distance to Evader'); ax_dist_inter.set_title('Inter-Pursuer Distance')
    ax_aoa.set_title('Angle of Attack vs Time')

    ax_z.axhline(y=8, color='r', linestyle='--', linewidth=1.5, label='z_min (8m)')
    ax_vel.axhline(y=6, color='r', linestyle='--', linewidth=1.5, label='v_min (6m/s)')
    ax_dist_evader.axhline(y=20, color='r', linestyle='--', linewidth=1.5, label='Capture (20m)')
    ax_dist_inter.axhline(y=20, color='r', linestyle='--', linewidth=1.5, label='Inter (20m)')
    
    for ax in [ax_z, ax_vel, ax_pitch, ax_yaw, ax_roll, ax_dist_evader, ax_dist_inter, ax_aoa]: ax.set_xlabel('Time (s)')
    for ax in [ax_pitch, ax_yaw, ax_roll, ax_aoa]: ax.set_ylabel('Angle (deg)')
    
    for ax in axes_2d: ax.legend(fontsize='small'); ax.grid(True)
    fig.tight_layout()

    # --- 动画更新函数 ---
    frame_interval = 20
    
    def update(frame):
        idx = frame * frame_interval
        if idx >= len(evader_hist): return []
        
        current_evader_hist = evader_hist[:idx+1]
        current_time_hist = time_steps[:idx+1]
        
        # 更新逃跑者数据
        line_evader.set_data_3d(current_evader_hist[:, 0], current_evader_hist[:, 1], current_evader_hist[:, 2])
        point_evader.set_data_3d([current_evader_hist[-1, 0]], [current_evader_hist[-1, 1]], [current_evader_hist[-1, 2]])
        line_evader_xy.set_data(current_evader_hist[:, 0], current_evader_hist[:, 1])
        line_evader_z.set_data(current_time_hist, current_evader_hist[:, 2])
        line_evader_vel.set_data(current_time_hist, current_evader_hist[:, 3])
        line_evader_pitch.set_data(current_time_hist, np.rad2deg(current_evader_hist[:, 4]))
        line_evader_yaw.set_data(current_time_hist, np.rad2deg(current_evader_hist[:, 5]))
        line_evader_roll.set_data(current_time_hist, np.rad2deg(current_evader_hist[:, 6]))
        line_evader_aoa.set_data(current_time_hist, np.rad2deg(current_evader_hist[:, 7])) # 新增

        # 更新追逐者数据
        for i in range(NUM_PURSUERS):
            pursuer_hist = pursuers_hist_list[i]
            if idx >= len(pursuer_hist): continue
            
            current_pursuer_hist = pursuer_hist[:idx+1]
            
            # 3D
            lines_pursuer[i].set_data_3d(current_pursuer_hist[:, 0], current_pursuer_hist[:, 1], current_pursuer_hist[:, 2])
            points_pursuer[i].set_data_3d([current_pursuer_hist[-1, 0]], [current_pursuer_hist[-1, 1]], [current_pursuer_hist[-1, 2]])
            axis_length = 14.0
            p_pos, p_theta, p_psi, p_phi = current_pursuer_hist[-1, 0:3], current_pursuer_hist[-1, 4], current_pursuer_hist[-1, 5], current_pursuer_hist[-1, 6]
            R = get_rotation_matrix(p_phi, p_theta, p_psi)
            x_axis = np.vstack([p_pos, p_pos + axis_length * R[:, 0]]).T; y_axis = np.vstack([p_pos, p_pos + axis_length * R[:, 1]]).T; z_axis = np.vstack([p_pos, p_pos + axis_length * R[:, 2]]).T
            lines_pursuer_x_3d[i].set_data_3d(x_axis[0,:], x_axis[1,:], x_axis[2,:]); lines_pursuer_y_3d[i].set_data_3d(y_axis[0,:], y_axis[1,:], y_axis[2,:]); lines_pursuer_z_3d[i].set_data_3d(z_axis[0,:], z_axis[1,:], z_axis[2,:])
            
            # 2D
            lines_pursuer_xy[i].set_data(current_pursuer_hist[:, 0], current_pursuer_hist[:, 1])
            lines_pursuer_z[i].set_data(current_time_hist, current_pursuer_hist[:, 2])
            lines_pursuer_vel[i].set_data(current_time_hist, current_pursuer_hist[:, 3])
            lines_pursuer_pitch[i].set_data(current_time_hist, np.rad2deg(current_pursuer_hist[:, 4]))
            lines_pursuer_yaw[i].set_data(current_time_hist, np.rad2deg(current_pursuer_hist[:, 5]))
            lines_pursuer_roll[i].set_data(current_time_hist, np.rad2deg(current_pursuer_hist[:, 6]))
            dist_to_evader = np.linalg.norm(current_pursuer_hist[:, 0:3] - current_evader_hist[:, 0:3], axis=1)
            lines_dist_evader[i].set_data(current_time_hist, dist_to_evader)
            lines_pursuer_aoa[i].set_data(current_time_hist, np.rad2deg(current_pursuer_hist[:, 7])) # 新增

        # 更新追逐者之间的距离
        pair_idx = 0
        for i, j in itertools.combinations(range(NUM_PURSUERS), 2):
            hist_i, hist_j = pursuers_hist_list[i][:idx+1], pursuers_hist_list[j][:idx+1]
            min_len = min(len(hist_i), len(hist_j))
            inter_dist = np.linalg.norm(hist_i[:min_len, 0:3] - hist_j[:min_len, 0:3], axis=1)
            lines_dist_inter[pair_idx].set_data(time_steps[:min_len], inter_dist)
            pair_idx += 1
            
        # 自动调整视图
        for ax in axes_2d: ax.relim(); ax.autoscale_view()
        all_x = np.concatenate([evader_hist[:, 0]] + [p[:, 0] for p in pursuers_hist_list]); all_y = np.concatenate([evader_hist[:, 1]] + [p[:, 1] for p in pursuers_hist_list]); all_z = np.concatenate([evader_hist[:, 2]] + [p[:, 2] for p in pursuers_hist_list])
        ax_3d.set_xlim(all_x.min()-10, all_x.max()+10); ax_3d.set_ylim(all_y.min()-10, all_y.max()+10); ax_3d.set_zlim(all_z.min()-10, all_z.max()+10)
        fig.suptitle(f'Multi-Agent Pursuit-Evasion: Time {current_time_hist[-1]:.2f}s', fontsize=16)
        
        # --- 将所有艺术家添加到返回列表 ---
        artists = [line_evader, point_evader, line_evader_xy, line_evader_z, line_evader_vel, line_evader_pitch, line_evader_yaw, line_evader_roll, line_evader_aoa]
        artists.extend(lines_dist_inter)
        for i in range(NUM_PURSUERS):
            artists.extend([
                lines_pursuer[i], points_pursuer[i], lines_pursuer_x_3d[i], lines_pursuer_y_3d[i], lines_pursuer_z_3d[i],
                lines_pursuer_xy[i], lines_pursuer_z[i], lines_pursuer_vel[i], lines_pursuer_pitch[i], lines_pursuer_yaw[i], lines_pursuer_roll[i],
                lines_dist_evader[i], lines_pursuer_aoa[i]
            ])
        return artists

    # --- 创建并保存动画 ---
    total_frames = len(time_steps) // frame_interval
    ani = animation.FuncAnimation(fig, update, frames=total_frames, blit=True, interval=50)
    
    output_gif = 'multi_pursuit_visualization.gif'
    print(f"Creating animation... Total frames: {total_frames}")
    print(f"Saving animation to '{output_gif}'... This may take a while.")
    ani.save(output_gif, writer='pillow', fps=20)
    print("GIF saved successfully!")