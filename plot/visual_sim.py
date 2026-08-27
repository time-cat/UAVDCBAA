import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.signal import savgol_filter
import os
from stl import mesh

# ==========================================
# 1. 样式配置
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 2. 轨迹与姿态预处理引擎 (核心重构区)
# ==========================================
def preprocess_trajectories(log_data):
    """
    预处理引擎：提取全局轨迹 -> 平滑轨迹 -> 通过曲线切线计算完美姿态
    """
    smoothed_data = {'attackers': {}, 'defenders': {}}
    
    for group in ['attackers', 'defenders']:
        for uid, data in log_data[group].items():
            alive_frames = []
            raw_pos =[]
            
            # 1. 提取所有存活帧的位置
            for i, record in enumerate(data):
                if record['alive']:
                    alive_frames.append(i)
                    raw_pos.append(record['state'][0:3] * 0.001)
            
            if len(alive_frames) == 0:
                continue
                
            raw_pos = np.array(raw_pos)
            n_points = len(raw_pos)
            
            # 2. 轨迹全局平滑 (Savitzky-Golay 滤波)
            # 根据数据长度自适应窗口大小，保证轨迹平滑且不丢失形状
            if n_points > 11:
                wl = min(121, n_points if n_points % 2 == 1 else n_points - 1)
                poly = 2
                pos_x = savgol_filter(raw_pos[:, 0], wl, poly)
                pos_y = savgol_filter(raw_pos[:, 1], wl, poly)
                pos_z = savgol_filter(raw_pos[:, 2], wl, poly)
            else:
                pos_x, pos_y, pos_z = raw_pos[:, 0], raw_pos[:, 1], raw_pos[:, 2]
                
            smoothed_pos = np.column_stack((pos_x, pos_y, pos_z))
            
            # 3. 计算切线向量 (差分) 并推导姿态
            angles = np.zeros((n_points, 3)) #[Theta(Pitch), Psi(Yaw), Phi(Roll)]
            
            if n_points > 1:
                grad_x = np.gradient(pos_x)
                grad_y = np.gradient(pos_y)
                grad_z = np.gradient(pos_z)
                
                # 计算偏航角 Psi (水平面指向)
                psi = np.arctan2(grad_y, grad_x)
                
                # 计算俯仰角 Theta (垂直面指向)
                speed2d = np.sqrt(grad_x**2 + grad_y**2)
                # 注意：右手坐标系中，Z轴向上，机头抬起意味着绕Y轴负向旋转
                theta = -np.arctan2(grad_z, speed2d) 
                
                # 计算滚转角 Phi (根据偏航角的变化率产生倾斜/压弯效果)
                d_psi = np.gradient(np.unwrap(psi))
                # 乘数可调，负号表示左转左压弯
                phi = -np.clip(d_psi * 2.0, -np.pi/3, np.pi/3) 
                
                angles = np.column_stack((theta, psi, phi))
            
            # 4. 组装数据，建立 帧索引 -> 状态 的映射
            frame_dict = {}
            for idx, frame_idx in enumerate(alive_frames):
                frame_dict[frame_idx] = {
                    'pos': smoothed_pos[idx],
                    'angles': angles[idx],
                    'trail_idx': idx # 用于截断轨迹尾迹
                }
                
            smoothed_data[group][uid] = {
                'frames': frame_dict,
                'full_trail': smoothed_pos # 完整平滑轨迹，供绘图时切片使用
            }
            
    return smoothed_data

def get_rotation_matrix(theta, psi, phi):
    """ 标准右手坐标系 XYZ 旋转矩阵 """
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    
    R_z = np.array([[c_psi, -s_psi, 0], [s_psi, c_psi, 0], [0, 0, 1]])
    R_y = np.array([[c_th, 0, s_th], [0, 1, 0], [-s_th, 0, c_th]])
    R_x = np.array([[1, 0, 0], [0, c_phi, -s_phi], [0, s_phi, c_phi]])
    
    R_fix = np.array([[-1,  0,  0],
                      [ 0, -1,  0],[ 0,  0,  1]])
    return R_z @ R_y @ R_x @ R_fix

# def get_rotation_matrix(theta, psi, phi):
#     """ 标准右手坐标系 XYZ 旋转矩阵 """
#     c_th, s_th = np.cos(theta), np.sin(theta)
#     c_psi, s_psi = np.cos(psi), np.sin(psi)
#     c_phi, s_phi = np.cos(phi), np.sin(phi)
    
#     R_z = np.array([[c_psi, -s_psi, 0], [s_psi, c_psi, 0], [0, 0, 1]])
#     R_y = np.array([[c_th, 0, s_th], [0, 1, 0], [-s_th, 0, c_th]])
#     R_x = np.array([[1, 0, 0], [0, c_phi, -s_phi], [0, s_phi, c_phi]])
    
#     return R_z @ R_y @ R_x

# ==========================================
# 3. 辅助几何与画图函数
# ==========================================
def get_uav_model_simple(scale=1.0):
    nose_x, wing_x, wing_y, top_z = 1.2, -0.5, 0.8, 0.4
    verts = np.array([[nose_x, 0, 0],   # 0: 机头
        [wing_x, -wing_y, 0],    # 1: 右翼
        [wing_x, wing_y, 0],     # 2: 左翼
        [-0.8, 0, 0],            # 3: 机尾
        [wing_x, 0, top_z]       # 4: 垂尾/顶部
    ]) * scale
    faces = [
        [0, 1, 4],[0, 2, 4], 
        [4, 1, 3],[4, 2, 3], 
        [0, 1, 3],  # 四边形的一半[0, 3, 2]   # 四边形的另一半
    ]
    unified_mesh = np.array([[verts[idx] for idx in face] for face in faces])
    return unified_mesh, None # 返回 None 是为了和 load_uav_model_detailed 接口保持一致

def load_uav_model_detailed(filepath, scale=0.0015):
    if os.path.exists(filepath):
        plane_mesh = mesh.Mesh.from_file(filepath)
        return plane_mesh.vectors * scale, None
    return get_uav_model_simple(scale * 200)

def get_perpendicular_vector(v):
    norm = np.linalg.norm(v)
    if norm < 1e-6: return np.array([0, 0, 1])
    v_norm = v / norm
    arbitrary = np.array([0, 0, 1])
    if np.abs(np.dot(v_norm, arbitrary)) > 0.9:
        arbitrary = np.array([0, 1, 0])
    perp = np.cross(v_norm, arbitrary)
    return perp / np.linalg.norm(perp)
    
def draw_3d_arrow(ax, p_from, p_to, color, dynamic_list, linestyle='-', linewidth=0.8, alpha=0.7, head_length=0.12):
    vec = p_to - p_from
    dist = np.linalg.norm(vec)
    if dist < 0.1: return 
    
    p_s = p_from + 0.1 * vec / dist
    p_e = p_to - 0.1 * vec / dist
    
    l, = ax.plot([p_s[0], p_e[0]], [p_s[1], p_e[1]],[p_s[2], p_e[2]], 
                 color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha)
    
    u, v, w = vec / dist
    q = ax.quiver(p_e[0]-u*head_length, p_e[1]-v*head_length, p_e[2]-w*head_length, 
                  u, v, w, length=head_length, color=color, alpha=alpha, 
                  normalize=True, arrow_length_ratio=1.0, linewidth=linewidth)
    
    dynamic_list.append(l)
    dynamic_list.append(q)

def generate_hemisphere(radius, center, resolution=30):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi / 2, resolution // 2)
    x = radius * np.outer(np.cos(u), np.sin(v)) + center[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + center[1]
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
    return x, y, z

# ==========================================
# 4. 主逻辑与渲染循环
# ==========================================
def run_visualization(model_mode='simple'):
    filename = "simulation_data.pkl"
    stl_path = "plot/plane_simplified.stl"
    print(f"Loading {filename}...")
    try:
        with open(filename, 'rb') as f:
            log_data = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: {filename} not found.")
        return

    dt = log_data['config']['dt']
    times = log_data['time']

    # --- 核心：执行数据预处理 ---
    print("Pre-processing trajectories and calculating smooth attitudes...")
    precomputed_data = preprocess_trajectories(log_data)

    gs_pos = np.array([0, 0, 0])
    target_r, gs_dete_r, gs_comm_r = 2.5, 4.0, 4.0
    def_dete_r, def_comm_r = 3.0, 3.0
    limit_range, Z_limit = 8.0, 8.0

    # --- 绘图初始化 ---
    fig = plt.figure(figsize=(10, 8))
    fig.subplots_adjust(top=0.95, bottom=0.0, left=0.03, right=0.97)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_proj_type('persp', focal_length=0.55)

    for axis in[ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor('none')  
        axis.line.set_color('none')  

    # 环境线框
    kw = {'color': 'black', 'linewidth': 1.3, 'zorder': 10}
    ax.plot([-limit_range, limit_range], [-limit_range, -limit_range],[0, 0], **kw)
    ax.plot([limit_range, limit_range],[-limit_range, limit_range], [0, 0], **kw)
    ax.plot([limit_range, -limit_range], [limit_range, limit_range], [0, 0], **kw)
    ax.plot([-limit_range, -limit_range],[limit_range, -limit_range], [0, 0], **kw)
    ax.plot([-limit_range, -limit_range], [-limit_range, -limit_range], [0, Z_limit], **kw)  
    ax.plot([-limit_range, -limit_range], [limit_range, limit_range],[0, Z_limit], **kw)    
    ax.plot([limit_range, limit_range],[limit_range, limit_range],[0, Z_limit], **kw)      
    ax.plot([-limit_range, -limit_range], [-limit_range, limit_range], [Z_limit, Z_limit], **kw)
    ax.plot([-limit_range, limit_range], [limit_range, limit_range],[Z_limit, Z_limit], **kw)
    
    grid_style = {'linewidth': 1.0, 'color': (0.5, 0.5, 0.5, 0.5), 'linestyle': '--'}
    ax.xaxis._axinfo["grid"].update(grid_style)
    ax.yaxis._axinfo["grid"].update(grid_style)
    ax.zaxis._axinfo["grid"].update(grid_style)
    ax.tick_params(axis='both', which='major', pad=-2.9)
    ax.tick_params(axis='z', which='major', pad=-1.6)

    # 绘制地面站与防御区
    hx, hy, hz = generate_hemisphere(gs_dete_r, gs_pos)
    ax.plot_surface(hx, hy, hz, color='blue', alpha=0.08, edgecolor='navy', linewidth=0.2, antialiased=True)
    ax.scatter(*gs_pos, color='black', marker='*', s=100, label="Ground Station")
    
    theta_circle = np.linspace(0, 2*np.pi, 100)
    cx, cy = gs_pos[0] + target_r * np.cos(theta_circle), gs_pos[1] + target_r * np.sin(theta_circle)
    ax.add_collection3d(Poly3DCollection([list(zip(cx, cy, np.zeros_like(cx)))], facecolors='gray', alpha=0.2))
    ax.plot(gs_pos[0] + gs_dete_r * np.cos(theta_circle), 
            gs_pos[1] + gs_dete_r * np.sin(theta_circle), 
            np.zeros_like(theta_circle), color='black', linewidth=0.7, alpha=0.7)

    # --- 模型与视觉对象初始化 ---
    if model_mode == 'detailed':
        model_verts, _ = load_uav_model_detailed(stl_path, scale=0.0024)
    else:
        model_verts, _ = get_uav_model_simple(scale=0.15)

    visuals = {'attackers': {}, 'defenders': {}}

    def create_agent(color):
        trail, = ax.plot([], [],[], color=color, linewidth=1.5, alpha=0.7)
        poly = Poly3DCollection(
            [np.zeros((3, 3))], alpha=0.8, facecolor=color, edgecolor='black', linewidth=0.2
        )
        ax.add_collection3d(poly)
        return {'trail': trail, 'body': poly}

    for aid in log_data['attackers']: visuals['attackers'][aid] = create_agent('#E63946')
    for did in log_data['defenders']: visuals['defenders'][did] = create_agent('#457B9D')

    dynamic_artists =[] 

    # --- 动画更新 ---
    def update(frame_idx):
        while dynamic_artists:
            dynamic_artists.pop().remove()
            
        current_time = times[frame_idx]
        
        att_c, def_c, pen_c = 0, 0, 0
        att_snapshot, def_snapshot = {}, {}
        
        # 遍历更新
        for event in log_data.get('events',[]):
            # 只要事件发生的时间小于等于当前帧的时间，且属于目标被摧毁事件，就 +1
            if event['t'] <= current_time and event['type'] == 'TARGET_DESTROYED':
                pen_c += 1

        for group in ['attackers', 'defenders']:
            for uid, obj in visuals[group].items():
                # 从预处理好的数据中获取当前帧数据
                agent_data = precomputed_data[group].get(uid, {})
                frame_data = agent_data.get('frames', {}).get(frame_idx)
                
                # 若无数据(死了或未出场)，隐藏即可
                if not frame_data:
                    obj['body'].set_verts([])       
                    obj['trail'].set_data([], [])    
                    obj['trail'].set_3d_properties([]) 
                    continue

                # 统计存活与渗透
                if group == 'attackers':
                    att_c += 1
                    att_snapshot[uid] = frame_data['pos']
                else:
                    def_c += 1
                    target_id = log_data[group][uid][frame_idx].get('target_id', None)
                    def_snapshot[uid] = (frame_data['pos'], target_id)

                # 1. 绘制模型 (利用预先算好的完美角度)
                pos = frame_data['pos']
                th, psi, phi = frame_data['angles']
                R = get_rotation_matrix(th, psi, phi)
                
                v_flat = model_verts.reshape(-1, 3)
                v_rot = (R @ v_flat.T).T + pos
                obj['body'].set_verts(v_rot.reshape(-1, 3, 3))
                
                # 2. 绘制尾迹 (直接切片预先平滑过的完整轨迹，视觉无缝且绝不抖动)
                t_idx = frame_data['trail_idx']
                # 截取最近的 80 个点作为尾焰长度，避免全图混乱
                start_idx = max(0, t_idx - 120) 
                trail_pts = agent_data['full_trail'][start_idx:t_idx+1]
                
                if len(trail_pts) > 1:
                    obj['trail'].set_data(trail_pts[:, 0], trail_pts[:, 1])
                    obj['trail'].set_3d_properties(trail_pts[:, 2])
        
        ax.set_title(f"Collaborative Engagement | Random | Time: ({current_time:.1f})s\n\n"
                     f"Attacker Alive: [{att_c}] Defender Alive: [{def_c}] Penetrated: [{pen_c}]", 
                     fontsize=20, fontweight='bold', y=1.0)

        # 边连线绘制 (与原逻辑相同，但现在使用绝对平滑后的位置 p_def 和 p_att)
        def_ids = list(def_snapshot.keys())
        for i in range(len(def_ids)):
            for j in range(i + 1, len(def_ids)):
                p1, p2 = def_snapshot[def_ids[i]][0], def_snapshot[def_ids[j]][0]
                if np.linalg.norm(p1 - p2) < def_comm_r:
                    draw_3d_arrow(ax, p1, p2, 'green', dynamic_artists, head_length=0.08)
                    draw_3d_arrow(ax, p2, p1, 'green', dynamic_artists, head_length=0.08)
        
        for _, (p_def, _) in def_snapshot.items():
            dist = np.linalg.norm(p_def - gs_pos)
            if dist < gs_comm_r: draw_3d_arrow(ax, gs_pos, p_def, 'green', dynamic_artists)
            if dist < def_comm_r: draw_3d_arrow(ax, p_def, gs_pos, 'green', dynamic_artists)

        for aid, p_att in att_snapshot.items():
            if np.linalg.norm(p_att - gs_pos) < gs_dete_r:
                draw_3d_arrow(ax, p_att, gs_pos, 'purple', dynamic_artists, linestyle='--')
            
            for did, (p_def, target_id) in def_snapshot.items():
                dist = np.linalg.norm(p_def - p_att)
                is_strike = (target_id == aid)
                is_detect = (dist < def_dete_r)
                
                if is_strike and is_detect:
                    perp = get_perpendicular_vector(p_att - p_def)
                    offset = perp * 0.05
                    draw_3d_arrow(ax, p_def + offset, p_att + offset, 'orange', dynamic_artists, linewidth=1.2)
                    draw_3d_arrow(ax, p_att - offset, p_def - offset, 'purple', dynamic_artists, linestyle='--')
                elif is_strike:
                    draw_3d_arrow(ax, p_def, p_att, 'orange', dynamic_artists, linewidth=1.2)
                elif is_detect:
                    draw_3d_arrow(ax, p_att, p_def, 'purple', dynamic_artists, linestyle='--')
        angle = -80 + frame_idx * 0.03  # -50 是初始角度，0.15 是旋转速度
        ax.view_init(elev=25, azim=angle)
    
    ax.set_xlim(-limit_range, limit_range)
    ax.set_ylim(-limit_range, limit_range)
    ax.set_zlim(0, Z_limit)
    ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
    ax.set_yticks([-6, -4, -2, 0, 2, 4, 6])
    ax.set_zticks([2, 4, 6])
    ax.set_box_aspect((1, 1, 0.63), zoom=0.97)

    print("Generating Animation...")
    ani = animation.FuncAnimation(fig, update, frames=range(0, len(times), 6), interval=33)
    ani.save("uav_engagement.gif", writer='pillow', fps=30)
    print("Done!")

if __name__ == "__main__":
    run_visualization()