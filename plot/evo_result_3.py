
import numpy as np
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as patches 
from matplotlib.gridspec import GridSpec
from scipy.signal import savgol_filter
import os
from stl import mesh
import networkx as nx

# ==========================================
# 0. 画布与字体设置 (适配 IEEE)
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix' 
plt.rcParams['axes.unicode_minus'] = True

# ==========================================
# 1. 轨迹与姿态预处理引擎 (同新版仿真对齐)
# ==========================================
def preprocess_trajectories(log_data):
    """
    预处理引擎：提取全局轨迹 -> 平滑轨迹 -> 通过曲线切线计算姿态
    """
    smoothed_data = {'attackers': {}, 'defenders': {}}
    
    for group in ['attackers', 'defenders']:
        for uid, data in log_data[group].items():
            alive_frames = []
            raw_pos = []
            
            for i, record in enumerate(data):
                if record['alive']:
                    alive_frames.append(i)
                    raw_pos.append(record['state'][0:3] * 0.001)
            
            if len(alive_frames) == 0:
                continue
                
            raw_pos = np.array(raw_pos)
            n_points = len(raw_pos)
            
            # 轨迹全局平滑 (Savitzky-Golay 滤波)
            if n_points > 11:
                wl = min(121, n_points if n_points % 2 == 1 else n_points - 1)
                poly = 2
                pos_x = savgol_filter(raw_pos[:, 0], wl, poly)
                pos_y = savgol_filter(raw_pos[:, 1], wl, poly)
                pos_z = savgol_filter(raw_pos[:, 2], wl, poly)
            else:
                pos_x, pos_y, pos_z = raw_pos[:, 0], raw_pos[:, 1], raw_pos[:, 2]
                
            smoothed_pos = np.column_stack((pos_x, pos_y, pos_z))
            
            angles = np.zeros((n_points, 3)) # [Theta, Psi, Phi]
            
            if n_points > 1:
                grad_x = np.gradient(pos_x)
                grad_y = np.gradient(pos_y)
                grad_z = np.gradient(pos_z)
                
                psi = np.arctan2(grad_y, grad_x)
                speed2d = np.sqrt(grad_x**2 + grad_y**2)
                theta = -np.arctan2(grad_z, speed2d) 
                
                d_psi = np.gradient(np.unwrap(psi))
                phi = -np.clip(d_psi * 2.0, -np.pi/3, np.pi/3) 
                
                angles = np.column_stack((theta, psi, phi))
            
            frame_dict = {}
            for idx, frame_idx in enumerate(alive_frames):
                frame_dict[frame_idx] = {
                    'pos': smoothed_pos[idx],
                    'angles': angles[idx],
                    'trail_idx': idx 
                }
                
            smoothed_data[group][uid] = {
                'frames': frame_dict,
                'full_trail': smoothed_pos 
            }
            
    return smoothed_data

def get_rotation_matrix(theta, psi, phi):
    """ 标准右手坐标系 XYZ 旋转矩阵与校正 """
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    
    R_z = np.array([[c_psi, -s_psi, 0], [s_psi, c_psi, 0], [0, 0, 1]])
    R_y = np.array([[c_th, 0, s_th], [0, 1, 0], [-s_th, 0, c_th]])
    R_x = np.array([[1, 0, 0], [0, c_phi, -s_phi], [0, s_phi, c_phi]])
    
    R_fix = np.array([[-1,  0,  0],
                      [ 0, -1,  0],[ 0,  0,  1]])
    return R_z @ R_y @ R_x @ R_fix

# ==========================================
# 2. 辅助几何与画图函数
# ==========================================
def get_uav_model_simple(scale=1.0):
    nose_x, wing_x, wing_y, top_z = 1.2, -0.5, 0.8, 0.4
    verts = np.array([[nose_x, 0, 0],   
        [wing_x, -wing_y, 0],    
        [wing_x, wing_y, 0],     
        [-0.8, 0, 0],            
        [wing_x, 0, top_z]       
    ]) * scale
    faces = [
        [0, 1, 4],[0, 2, 4], 
        [4, 1, 3],[4, 2, 3], 
        [0, 1, 3]
    ]
    unified_mesh = np.array([[verts[idx] for idx in face] for face in faces])
    return unified_mesh, None

def load_uav_model_detailed(filepath, scale=0.0015):
    if os.path.exists(filepath):
        plane_mesh = mesh.Mesh.from_file(filepath)
        return plane_mesh.vectors * scale, None
    return get_uav_model_simple(scale * 200)

def generate_hemisphere(radius, center, resolution=30):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi / 2, resolution // 2)
    x = radius * np.outer(np.cos(u), np.sin(v)) + center[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + center[1]
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
    return x, y, z

def get_closest_frame(times, t_target):
    if not times: return 0
    return min(range(len(times)), key=lambda i: abs(times[i] - t_target))

def get_short_name(uid, group):
    uid_str = str(uid)
    prefix = 'A' if group == 'attackers' else 'D'
    if '_' in uid_str:
        parts = uid_str.split('_')
        try:
            num = int(parts[-1])
            return f"{prefix}{num}"
        except ValueError:
            pass
    return f"{prefix}{uid_str}"

# ==========================================
# 3. 上层左侧：3D局部交战场景
# ==========================================
def plot_3d_scenario(ax, log_data, precomputed_data, t_start, t_end, base_vectors):
    times = log_data['time']
    frame_start = get_closest_frame(times, t_start)
    frame_end = get_closest_frame(times, t_end)
    
    gs_pos = np.array([0, 0, 0])
    target_r = 2.5
    gs_dete_r = 4.0
    gs_comm_r = 4.0

    attackers_data = log_data.get('attackers', {})
    defenders_data = log_data.get('defenders', {})

    ax.set_proj_type('persp', focal_length=0.8)
    
    # 绘制地面站与警戒、通信半径面
    hx_d, hy_d, hz_d = generate_hemisphere(gs_dete_r, gs_pos, resolution=30)
    ax.plot_surface(hx_d, hy_d, hz_d, color='blue', edgecolor='gray', alpha=0.11, linewidth=0.018, antialiased=True)
    ax.scatter([gs_pos[0]], [gs_pos[1]], [gs_pos[2]], color='blue', marker='*', s=60, alpha=0.8, label="Ground Station")

    theta_circle = np.linspace(0, 2*np.pi, 100)
    cx, cy = gs_pos[0] + target_r * np.cos(theta_circle), gs_pos[1] + target_r * np.sin(theta_circle)
    cz = np.zeros_like(theta_circle)
    ax.add_collection3d(Poly3DCollection([list(zip(cx, cy, cz))], facecolors='gray', edgecolors='black', linewidths=0.5, alpha=0.2))

    circle_x = gs_pos[0] + gs_dete_r * np.cos(theta_circle)
    circle_y = gs_pos[1] + gs_dete_r * np.sin(theta_circle)
    circle_z = np.zeros_like(theta_circle)
    ax.plot(circle_x, circle_y, circle_z, color='black', linewidth=0.7, alpha=0.7, zorder=3)
    
    # 绘制半径指示器 (R_s^c, R_s^d, R_s^w)
    angle_c_azimuth = -np.pi / 2    
    angle_d_azimuth = -np.pi / 2    
    angle_w_azimuth = np.pi / 6     
    angle_c_elev = 0                 
    angle_d_elev = np.pi / 3         
    angle_w_elev = 0                 
    
    rc_x = gs_comm_r * np.cos(angle_c_elev) * np.cos(angle_c_azimuth)
    rc_y = gs_comm_r * np.cos(angle_c_elev) * np.sin(angle_c_azimuth)
    rc_z = gs_comm_r * np.sin(angle_c_elev)
    rd_x = gs_dete_r * np.cos(angle_d_elev) * np.cos(angle_d_azimuth)
    rd_y = gs_dete_r * np.cos(angle_d_elev) * np.sin(angle_d_azimuth)
    rd_z = gs_dete_r * np.sin(angle_d_elev)
    rw_x = target_r * np.cos(angle_w_elev) * np.cos(angle_w_azimuth)
    rw_y = target_r * np.cos(angle_w_elev) * np.sin(angle_w_azimuth)
    rw_z = target_r * np.sin(angle_w_elev)
    
    ax.quiver(gs_pos[0], gs_pos[1], gs_pos[2], rc_x, rc_y, rc_z, 
              color='black', linestyle='-', linewidth=1.0, arrow_length_ratio=0.1, zorder=4)
    ax.text(gs_pos[0] + rc_x * 0.7 + 1.2, gs_pos[1] + rc_y * 0.8, gs_pos[2] + rc_z * 0.5 + 0.5, 
            r'$R_s^c$', color='black', fontsize=11, fontweight='bold', zorder=5)
    
    ax.quiver(gs_pos[0], gs_pos[1], gs_pos[2], rd_x, rd_y, rd_z, 
              color='black', linestyle='-', linewidth=1.0, arrow_length_ratio=0.1, zorder=4)
    ax.text(gs_pos[0] + rd_x * 0.95 + 0.1, gs_pos[1] + rd_y * 0.87, gs_pos[2] + rd_z * 0.9, 
            r'$R_s^d$', color='black', fontsize=11, fontweight='bold', zorder=5)
    
    ax.quiver(gs_pos[0], gs_pos[1], gs_pos[2], rw_x, rw_y, rw_z, 
              color='black', linestyle='-', linewidth=1.0, arrow_length_ratio=0.1, zorder=4) 
    ax.text(gs_pos[0] + rw_x * 1.2, gs_pos[1] + rw_y * 0.9, gs_pos[2] + rw_z * 0.7, 
            r'$R_s^w$', color='black', fontsize=11, fontweight='bold', zorder=5)
    
    active_positions = []

    def draw_agents_and_traj(agent_ids, group_name, color):
        for uid in agent_ids:
            if 'gs' in str(uid).lower(): continue
            
            agent_data = precomputed_data[group_name].get(uid)
            if not agent_data: continue
            
            frames_dict = agent_data.get('frames', {})
            
            # 1. 截取处于 [frame_start, frame_end] 区间的存活轨迹段并绘制
            valid_trail_indices = [
                frames_dict[f]['trail_idx'] 
                for f in range(frame_start, frame_end + 1) 
                if f in frames_dict
            ]
            
            if len(valid_trail_indices) > 1:
                start_trail_idx = min(valid_trail_indices)
                end_trail_idx = max(valid_trail_indices)
                traj_segment = agent_data['full_trail'][start_trail_idx:end_trail_idx + 1]
                ax.plot(traj_segment[:, 0], traj_segment[:, 1], traj_segment[:, 2], color=color, linewidth=1.5, alpha=0.7)
            
            # 2. 找到 frame_end 或之前最后存活的帧，绘制无人机姿态模型
            last_alive_f = None
            for f in range(frame_start, frame_end + 1):
                if f in frames_dict:
                    last_alive_f = f
                    active_positions.append(frames_dict[f]['pos']) 
                    
            if last_alive_f is not None:
                frame_data = frames_dict[last_alive_f]
                pos = frame_data['pos']
                th, psi, phi = frame_data['angles']
                R = get_rotation_matrix(th, psi, phi)
                
                is_currently_alive = frame_end in frames_dict
                
                if base_vectors is not None:
                    v_flat = base_vectors.reshape(-1, 3)
                    v_rot = (R @ v_flat.T).T + pos
                    poly = Poly3DCollection(v_rot.reshape(-1, 3, 3), alpha=0.9 if is_currently_alive else 0.4)
                    poly.set_facecolor(color if is_currently_alive else 'gray')
                    poly.set_edgecolor('black')
                    poly.set_linewidth(0.1)
                    ax.add_collection3d(poly)
                else:
                    ax.scatter(pos[0], pos[1], pos[2], color=color if is_currently_alive else 'gray', s=25)
                
                if is_currently_alive:
                    short_name = get_short_name(uid, group_name)
                    ax.text(pos[0], pos[1], pos[2]+0.3, short_name, color=color, fontsize=7)

    draw_agents_and_traj(sorted(attackers_data.keys()), 'attackers', 'red')
    draw_agents_and_traj(sorted(defenders_data.keys()), 'defenders', 'blue')

    # ================= 自适应且对称的视场限制逻辑 =================
    
    x_lim, y_lim, z_lim = (-5.0, 5.0), (-5.0, 5.0), (0.0, 4.5)

    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_zlim(z_lim)
    
    # 设定与对称视场大小相符的精细刻度
    ax.set_xticks(np.linspace(x_lim[0], x_lim[1], 5).round(1))
    ax.set_yticks(np.linspace(y_lim[0], y_lim[1], 5).round(1))
    ax.set_zticks(np.linspace(z_lim[0], z_lim[1], 4).round(1))
    
    # 提高竖直方向比例
    ax.set_box_aspect((1, 1, 0.62), zoom=1.0)
    ax.view_init(elev=35, azim=-6)
    ax.set_title(f"Local Zoom-in Trajectory ({t_start}s \u2013 {t_end}s)", fontweight='bold', y=0.98)

    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor('none')  
        axis.line.set_color('none')      

    # 绘制对称的3D立方体边框
    x_l, x_h = x_lim
    y_l, y_h = y_lim
    z_l, z_h = z_lim
    kw = {'color': 'black', 'linewidth': 1.3, 'zorder': 10}
    ax.plot([x_l, x_h], [y_l, y_l], [z_l, z_l], **kw)
    ax.plot([x_h, x_h], [y_l, y_h], [z_l, z_l], **kw)
    ax.plot([x_h, x_l], [y_h, y_h], [z_l, z_l], **kw)
    ax.plot([x_l, x_l], [y_h, y_l], [z_l, z_l], **kw)
    ax.plot([x_l, x_l], [y_l, y_l], [z_l, z_h], **kw)  
    ax.plot([x_l, x_l], [y_h, y_h], [z_l, z_h], **kw)    
    ax.plot([x_h, x_h], [y_h, y_h], [z_l, z_h], **kw)      
    ax.plot([x_l, x_l], [y_l, y_h], [z_h, z_h], **kw)
    ax.plot([x_l, x_h], [y_h, y_h], [z_h, z_h], **kw)
    
    grid_style = {'linewidth': 1.3, 'color': (0.5, 0.5, 0.5, 0.4), 'linestyle': '--'}
    ax.xaxis._axinfo["grid"].update(grid_style)
    ax.yaxis._axinfo["grid"].update(grid_style)
    ax.zaxis._axinfo["grid"].update(grid_style)
    ax.tick_params(axis='x', which='major', pad=1.0, labelsize=11)
    ax.tick_params(axis='y', which='major', pad=1.0, labelsize=11)
    ax.tick_params(axis='z', which='major', pad=0.5, labelsize=11)

# ==========================================
# 4. 上层右侧：拓扑网络图
# ==========================================
def plot_network_graph(ax, log_data, precomputed_data, t_target, title):
    times = log_data['time']
    frame_idx = get_closest_frame(times, t_target)
    
    gs_comm_r, gs_dete_r = 4.0, 4.0
    def_comm_r, def_dete_r = 3.0, 3.0
    
    G = nx.MultiDiGraph()
    G.add_node("GS", group="GS", alive=True, phys_pos=np.array([0.0, 0.0, 0.0]))
    
    for group in ["attackers", "defenders"]:
        for uid, data_list in log_data.get(group, {}).items():
            if 'gs' in str(uid).lower(): continue 
            
            agent_data = precomputed_data[group].get(uid)
            if not agent_data: continue
            
            frames_dict = agent_data.get('frames', {})
            
            if frame_idx in frames_dict:
                pos_3d = frames_dict[frame_idx]['pos']
                is_alive = True
            else:
                is_alive = False
                past_frames = [f for f in frames_dict.keys() if f <= frame_idx]
                if past_frames:
                    pos_3d = frames_dict[max(past_frames)]['pos']
                else:
                    pos_3d = np.array([0.0, 0.0, 0.0])
            
            short_name = get_short_name(uid, group)
            G.add_node(uid, group=group, alive=is_alive, record=log_data[group][uid][frame_idx], 
                       short_name=short_name, phys_pos=pos_3d)
    
    for u, d_u in G.nodes(data=True):
        if u == "GS" or not d_u.get('alive', False): continue
        u_pos = d_u['phys_pos']
        
        if d_u['group'] == 'defenders':
            for v, d_v in G.nodes(data=True):
                if v != u and v != "GS" and d_v.get('group') == 'defenders' and d_v.get('alive', False):
                    v_pos = d_v['phys_pos']
                    if np.linalg.norm(u_pos - v_pos) < def_comm_r:
                        G.add_edge(u, v, type='comm', color='green')
            
            if np.linalg.norm(u_pos) < def_comm_r:
                G.add_edge(u, "GS", type='comm', color='green')
            if np.linalg.norm(u_pos) < gs_comm_r:
                G.add_edge("GS", u, type='comm', color='green')
                
            for v, d_v in G.nodes(data=True):
                if v != "GS" and d_v.get('group') == 'attackers' and d_v.get('alive', False):
                    v_pos = d_v['phys_pos']
                    dist = np.linalg.norm(u_pos - v_pos)
                    
                    if dist < def_dete_r:
                        G.add_edge(u, v, type='detect', color='purple')
                        
                    target_id = d_u['record'].get('target_id', d_u['record'].get('target', None))
                    
                    is_strike = False
                    if str(target_id) == str(v):
                        is_strike = True
                    elif isinstance(target_id, int):
                        try:
                            if target_id == int(str(v).split('_')[-1]):
                                is_strike = True
                        except ValueError:
                            pass
                            
                    if is_strike:
                        G.add_edge(u, v, type='strike', color='orange')
                        
        if d_u['group'] == 'attackers' and d_u.get('alive', False):
            if np.linalg.norm(u_pos) < gs_dete_r:
                G.add_edge("GS", u, type='detect', color='purple')

    draw_pos = {}
    atts = [n for n, d in G.nodes(data=True) if d['group'] == 'attackers']
    defs = [n for n, d in G.nodes(data=True) if d['group'] == 'defenders']
    
    def sort_key(name):
        try: return int(str(name).split('_')[-1])
        except ValueError: return str(name)
    atts.sort(key=sort_key)
    defs.sort(key=sort_key)
    
    def assign_chunk_layout(nodes, y_base, y_step, chunk_size=9):
        spacing = 1.0  
        for i, node in enumerate(nodes):
            row_idx = i // chunk_size
            col_idx = i % chunk_size
            nodes_in_this_row = min(chunk_size, len(nodes) - row_idx * chunk_size)
            start_x = -(nodes_in_this_row - 1) * spacing / 2.0
            x_val = start_x + col_idx * spacing
            y_val = y_base + row_idx * y_step
            draw_pos[node] = (x_val, y_val)

    draw_pos["GS"] = (0, -1.2)
    # 将 chunk_size 从 8 修改为 9，使 18 个节点精确划分为对称的 2 排
    assign_chunk_layout(defs, y_base=-0.5, y_step=0.7, chunk_size=9)
    assign_chunk_layout(atts, y_base=1.0, y_step=0.7, chunk_size=9)

    ax.set_title(title, fontweight='bold', y=0.91)
    ax.axis('off')
    
    alive_atts = [n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='attackers' and d['alive']]
    dead_atts  = [n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='attackers' and not d['alive']]
    alive_defs = [n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='defenders' and d['alive']]
    dead_defs  = [n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='defenders' and not d['alive']]
    
    nx.draw_networkx_nodes(G, draw_pos, nodelist=["GS"], ax=ax, node_size=380, node_color='black', node_shape='*')
    nx.draw_networkx_nodes(G, draw_pos, nodelist=alive_atts, ax=ax, node_size=170, node_color='red', node_shape='o', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=dead_atts, ax=ax, node_size=190, node_color='gray', node_shape='X', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=alive_defs, ax=ax, node_size=170, node_color='blue', node_shape='o', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=dead_defs, ax=ax, node_size=190, node_color='gray', node_shape='X', alpha=0.9)
    
    labels_dict = {n: (n if n == "GS" else d['short_name']) for n, d in G.nodes(data=True)}
    nx.draw_networkx_labels(G, draw_pos, labels=labels_dict, ax=ax, font_size=6, font_color='white')
    
    edges = G.edges(data=True)
    colors = [data['color'] for u, v, data in edges]
    
    nx.draw_networkx_edges(G, draw_pos, ax=ax, edge_color=colors, arrows=True, arrowsize=7, 
                           connectionstyle="arc3,rad=0.15", alpha=0.65, width=1.2)
    
    ax.margins(x=0.12) 
    ax.autoscale_view() 
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    pad_bottom = 0.026
    pad_top = 0.045
    ax.set_ylim(y_min - pad_bottom * y_range, y_max + pad_top * y_range)

# ==========================================
# 5. 主函数与图表组装
# ==========================================
def main():
    data_file = "simulation_data_18_18.pkl"
    stl_filepath = "plot/plane_simplified.stl"
    
    if not os.path.exists(data_file):
        print(f"Warning: Data file {data_file} not found. Ensure it is in the path.")
        return
    with open(data_file, 'rb') as f:
        log_data = pickle.load(f)

    print("Pre-processing trajectories and calculating smooth attitudes...")
    precomputed_data = preprocess_trajectories(log_data)

    base_vectors, _ = load_uav_model_detailed(stl_filepath, scale=0.0024) 

    # ================= 布局设置优化 =================
    # 建立 1x3 的列布局。
    fig = plt.figure(figsize=(14, 6.0))
    gs_top = GridSpec(
        1, 3, 
        width_ratios=[1.2, 1.0, 1.0], 
        wspace=-0.15, 
        top=0.86, 
        bottom=0.08, 
        left=0.02, 
        right=0.98
    )
    
    ax_3d = fig.add_subplot(gs_top[0], projection='3d')
    ax_net1 = fig.add_subplot(gs_top[1])
    ax_net2 = fig.add_subplot(gs_top[2])

    print("Plotting 3D Trajectories...")
    plot_3d_scenario(ax_3d, log_data, precomputed_data, t_start=40, t_end=60, base_vectors=base_vectors)
    
    print("Plotting Network Graphs...")
    plot_network_graph(ax_net1, log_data, precomputed_data, t_target=40, title="Network Topology (T = 40s)")
    plot_network_graph(ax_net2, log_data, precomputed_data, t_target=60, title="Network Topology (T = 60s)")

    # ================= 图例配置 =================
    legend_elements = [
        Line2D([0], [0], color='red', lw=3.0, label='Intruder'),
        Line2D([0], [0], color='blue', lw=3.0, label='Defender'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='black', markersize=15, label='Ground Station'),
        Line2D([0], [0], color='green', linestyle='-', lw=1.8, label='Comm. Edge'),   
        Line2D([0], [0], color='purple', linestyle='-', lw=1.8, label='Detect Edge'), 
        Line2D([0], [0], color='orange', linestyle='-', lw=1.8, label='Strike Edge')  
    ]
    # 对齐至纵向拉伸后画幅的顶部，保持完美衔接
    fig.legend(handles=legend_elements, loc='upper center', ncol=6, fontsize=12, bbox_to_anchor=(0.5, 0.916))

    save_path = "evo_result.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight', dpi=300)
    print(f"Saved figure to {save_path}")

if __name__ == '__main__':
    main()
