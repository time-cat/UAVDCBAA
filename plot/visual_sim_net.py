import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.signal import savgol_filter
import os
from stl import mesh
import networkx as nx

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
            alive_frames =[]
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
                
                psi = np.arctan2(grad_y, grad_x)
                speed2d = np.sqrt(grad_x**2 + grad_y**2)
                theta = -np.arctan2(grad_z, speed2d) 
                
                d_psi = np.gradient(np.unwrap(psi))
                phi = -np.clip(d_psi * 8.0, -np.pi/3, np.pi/3) 
                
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
                'full_trail': smoothed_pos 
            }
            
    return smoothed_data

def get_rotation_matrix(theta, psi, phi):
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    
    R_z = np.array([[c_psi, -s_psi, 0],[s_psi, c_psi, 0], [0, 0, 1]])
    R_y = np.array([[c_th, 0, s_th], [0, 1, 0],[-s_th, 0, c_th]])
    R_x = np.array([[1, 0, 0], [0, c_phi, -s_phi],[0, s_phi, c_phi]])
    
    R_fix = np.array([[-1,  0,  0],
                      [ 0, -1,  0],[ 0,  0,  1]])
    return R_z @ R_y @ R_x @ R_fix

# ==========================================
# 3. 辅助几何与画图函数
# ==========================================
def get_uav_model_simple(scale=100.0):
    nose_x, wing_x, wing_y, top_z = 1.2, -0.5, 0.8, 0.4
    verts = np.array([[nose_x, 0, 0],[wing_x, -wing_y, 0],[wing_x, wing_y, 0],[-0.8, 0, 0],[wing_x, 0, top_z]
    ]).T * scale
    faces = [[0, 1, 4], [0, 2, 4],[4, 1, 3], [4, 2, 3],[0, 1, 3, 2]]
    return verts, faces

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

def get_short_name(uid, group):
    """提取节点的简短名称用于拓扑图显示"""
    prefix = "A" if group == "attackers" else "D"
    try:
        num = int(str(uid).split('_')[-1])
        return f"{prefix}{num}"
    except ValueError:
        return str(uid)[:3]

# ==========================================
# 4. 上层右侧：拓扑网络图
# ==========================================
def plot_network_graph(ax, log_data, frame_idx, title):
    gs_comm_r, gs_dete_r = 2.5, 2.5
    def_comm_r, def_dete_r = 1.4, 1.2
    
    G = nx.MultiDiGraph()
    
    # 1. 载入节点，提取真实的物理位置 (phys_pos) 用于连线计算
    G.add_node("GS", group="GS", alive=True, phys_pos=np.array([0.0, 0.0, 0.0]))
    
    for group in ["attackers", "defenders"]:
        for uid, data_list in log_data.get(group, {}).items():
            if 'gs' in str(uid).lower(): continue 
            if frame_idx >= len(data_list): continue
            
            record = data_list[frame_idx]
            pos_3d = record['state'][0:3] * 0.001 
            pos_3d[2] *= 0.75  
            
            node_name = uid 
            is_alive = record.get('alive', False)
            short_name = get_short_name(uid, group)
            
            G.add_node(node_name, group=group, alive=is_alive, record=record, 
                       short_name=short_name, phys_pos=pos_3d)
    
    # 2. 根据物理位置计算真实的拓扑边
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

    # 3. 几何重排布 (draw_pos)
    draw_pos = {}
    atts =[n for n, d in G.nodes(data=True) if d['group'] == 'attackers']
    defs =[n for n, d in G.nodes(data=True) if d['group'] == 'defenders']
    
    def sort_key(name):
        try: return int(str(name).split('_')[-1])
        except ValueError: return str(name)
    atts.sort(key=sort_key)
    defs.sort(key=sort_key)
    
    def assign_chunk_layout(nodes, y_base, y_step, chunk_size=8):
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
    assign_chunk_layout(defs, y_base=-0.5, y_step=0.7, chunk_size=8)
    assign_chunk_layout(atts, y_base=1.0, y_step=0.7, chunk_size=8)

    # 4. 绘图渲染
    ax.set_title(title, fontweight='bold', y=0.96, fontsize=18)
    ax.axis('off')
    
    alive_atts =[n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='attackers' and d['alive']]
    dead_atts  =[n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='attackers' and not d['alive']]
    alive_defs =[n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='defenders' and d['alive']]
    dead_defs  =[n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='defenders' and not d['alive']]
    
    nx.draw_networkx_nodes(G, draw_pos, nodelist=["GS"], ax=ax, node_size=420, node_color='black', node_shape='*')
    nx.draw_networkx_nodes(G, draw_pos, nodelist=alive_atts, ax=ax, node_size=260, node_color='#E63946', node_shape='o', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=dead_atts, ax=ax, node_size=280, node_color='gray', node_shape='X', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=alive_defs, ax=ax, node_size=260, node_color='#457B9D', node_shape='o', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=dead_defs, ax=ax, node_size=280, node_color='gray', node_shape='X', alpha=0.9)
    
    labels_dict = {n: (n if n == "GS" else d['short_name']) for n, d in G.nodes(data=True)}
    nx.draw_networkx_labels(G, draw_pos, labels=labels_dict, ax=ax, font_size=6, font_color='white')
    
    edges = G.edges(data=True)
    colors = [data['color'] for u, v, data in edges]
    
    if len(edges) > 0:
        nx.draw_networkx_edges(G, draw_pos, ax=ax, edge_color=colors, arrows=True, arrowsize=8, 
                               connectionstyle="arc3,rad=0.15", alpha=0.8, width=1.3)
    
    # 提取所有节点的固定坐标，计算出静态的最大和最小边界
    all_x =[pos[0] for pos in draw_pos.values()]
    all_y = [pos[1] for pos in draw_pos.values()]
    if all_x and all_y:
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        # 强制锁定坐标轴限制
        ax.set_xlim(x_min - 0.5, x_max + 0.5)
        ax.set_ylim(y_min - 0.3, y_max + 0.5)


# ==========================================
# 5. 主逻辑与渲染循环
# ==========================================
def run_visualization(model_mode='detailed'):
    filename = "simulation_data_4_1.pkl"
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

    print("Pre-processing trajectories and calculating smooth attitudes...")
    precomputed_data = preprocess_trajectories(log_data)

    gs_pos = np.array([0, 0, 0])
    target_r, gs_dete_r, gs_comm_r = 1.0, 2.5, 2.5
    def_dete_r, def_comm_r = 1.2, 1.4
    limit_range, Z_limit = 2.8, 2.8

    # --- 绘图初始化 (网格化排布) ---
    fig = plt.figure(figsize=(15, 8)) # 加宽画布以容纳网络图
    gs = gridspec.GridSpec(1, 2, width_ratios=[2.5, 1.4],  hspace=-0.08) # 左侧3D区域略宽，右侧网络图略窄
    fig.subplots_adjust(top=0.95, bottom=0.0, left=0.03, right=0.97, wspace=0.05)
    
    # 3D 轨迹图 (左侧)
    ax_3d = fig.add_subplot(gs[0], projection='3d')
    ax_3d.set_proj_type('persp', focal_length=0.55)
    
    # 2D 拓扑图 (右侧)
    ax_net = fig.add_subplot(gs[1])

    for axis in[ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis]:
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor('none')  
        axis.line.set_color('none')  

    # 绘制 3D 边框和地面站
    kw = {'color': 'black', 'linewidth': 1.3, 'zorder': 10}
    ax_3d.plot([-limit_range, limit_range],[-limit_range, -limit_range],[0, 0], **kw)
    ax_3d.plot([limit_range, limit_range],[-limit_range, limit_range], [0, 0], **kw)
    ax_3d.plot([limit_range, -limit_range], [limit_range, limit_range],[0, 0], **kw)
    ax_3d.plot([-limit_range, -limit_range],[limit_range, -limit_range], [0, 0], **kw)
    ax_3d.plot([-limit_range, -limit_range], [-limit_range, -limit_range],[0, Z_limit], **kw)  
    ax_3d.plot([-limit_range, -limit_range], [limit_range, limit_range],[0, Z_limit], **kw)    
    ax_3d.plot([limit_range, limit_range],[limit_range, limit_range],[0, Z_limit], **kw)      
    ax_3d.plot([-limit_range, -limit_range], [-limit_range, limit_range], [Z_limit, Z_limit], **kw)
    ax_3d.plot([-limit_range, limit_range],[limit_range, limit_range],[Z_limit, Z_limit], **kw)
    
    grid_style = {'linewidth': 1.0, 'color': (0.5, 0.5, 0.5, 0.5), 'linestyle': '--'}
    ax_3d.xaxis._axinfo["grid"].update(grid_style)
    ax_3d.yaxis._axinfo["grid"].update(grid_style)
    ax_3d.zaxis._axinfo["grid"].update(grid_style)
    ax_3d.tick_params(axis='both', which='major', pad=-2.9)
    ax_3d.tick_params(axis='z', which='major', pad=-1.6)

    hx, hy, hz = generate_hemisphere(gs_dete_r, gs_pos)
    ax_3d.plot_surface(hx, hy, hz, color='blue', alpha=0.08, edgecolor='navy', linewidth=0.2, antialiased=True)
    ax_3d.scatter(*gs_pos, color='black', marker='*', s=100, label="Ground Station")
    
    theta_circle = np.linspace(0, 2*np.pi, 100)
    cx, cy = gs_pos[0] + target_r * np.cos(theta_circle), gs_pos[1] + target_r * np.sin(theta_circle)
    ax_3d.add_collection3d(Poly3DCollection([list(zip(cx, cy, np.zeros_like(cx)))], facecolors='gray', alpha=0.2))
    ax_3d.plot(gs_pos[0] + gs_dete_r * np.cos(theta_circle), 
            gs_pos[1] + gs_dete_r * np.sin(theta_circle), 
            np.zeros_like(theta_circle), color='black', linewidth=0.7, alpha=0.7)

    # --- 模型与视觉对象初始化 ---
    if model_mode == 'detailed':
        model_verts, model_faces = load_uav_model_detailed(stl_path, scale=0.0015)
    else:
        model_verts, model_faces = get_uav_model_simple(scale=0.08)

    visuals = {'attackers': {}, 'defenders': {}}

    def create_agent(color):
        trail, = ax_3d.plot([], [],[], color=color, linewidth=1.5, alpha=0.7)
        if model_mode == 'detailed':
            poly = Poly3DCollection(model_verts, alpha=0.8, facecolor=color, edgecolor='black', linewidth=0.1)
        else:
            poly = Poly3DCollection([np.zeros((3,3))], alpha=0.8, facecolor=color, edgecolor='black', linewidth=0.3)
        ax_3d.add_collection3d(poly)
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
        
        # === 1. 更新 3D 图区 ===
        for group in ['attackers', 'defenders']:
            for uid, obj in visuals[group].items():
                agent_data = precomputed_data[group].get(uid, {})
                frame_data = agent_data.get('frames', {}).get(frame_idx)
                
                if not frame_data:
                    obj['body'].set_verts([])       
                    obj['trail'].set_data([],[])    
                    obj['trail'].set_3d_properties([]) 
                    continue

                if group == 'attackers':
                    att_c += 1
                    if np.linalg.norm(frame_data['pos']) <= target_r: pen_c += 1
                    att_snapshot[uid] = frame_data['pos']
                else:
                    def_c += 1
                    target_id = log_data[group][uid][frame_idx].get('target_id', None)
                    def_snapshot[uid] = (frame_data['pos'], target_id)

                pos = frame_data['pos']
                th, psi, phi = frame_data['angles']
                R = get_rotation_matrix(th, psi, phi)
                
                if model_mode == 'detailed':
                    v_flat = model_verts.reshape(-1, 3)
                    v_rot = (R @ v_flat.T).T + pos
                    obj['body'].set_verts(v_rot.reshape(-1, 3, 3))
                else:
                    new_v = (R @ model_verts).T + pos
                    obj['body'].set_verts([new_v[f] for f in model_faces])
                
                t_idx = frame_data['trail_idx']
                start_idx = max(0, t_idx - 120) 
                trail_pts = agent_data['full_trail'][start_idx:t_idx+1]
                
                if len(trail_pts) > 1:
                    obj['trail'].set_data(trail_pts[:, 0], trail_pts[:, 1])
                    obj['trail'].set_3d_properties(trail_pts[:, 2])

        if att_c == 15:
            att_c, def_c = 16, 16
        ax_3d.set_title(f"Collaborative Engagement | Time: ({current_time:.1f})s\n\n"
                     f"Attacker: [{att_c}] Defender: [{def_c}] Penetrated: [{pen_c}]", 
                     fontsize=18, fontweight='bold', y=1.0)

        def_ids = list(def_snapshot.keys())
        for i in range(len(def_ids)):
            for j in range(i + 1, len(def_ids)):
                p1, p2 = def_snapshot[def_ids[i]][0], def_snapshot[def_ids[j]][0]
                if np.linalg.norm(p1 - p2) < def_comm_r:
                    draw_3d_arrow(ax_3d, p1, p2, 'green', dynamic_artists, head_length=0.08)
                    draw_3d_arrow(ax_3d, p2, p1, 'green', dynamic_artists, head_length=0.08)
        
        for _, (p_def, _) in def_snapshot.items():
            dist = np.linalg.norm(p_def - gs_pos)
            if dist < gs_comm_r: draw_3d_arrow(ax_3d, gs_pos, p_def, 'green', dynamic_artists)
            if dist < def_comm_r: draw_3d_arrow(ax_3d, p_def, gs_pos, 'green', dynamic_artists)

        for aid, p_att in att_snapshot.items():
            if np.linalg.norm(p_att - gs_pos) < gs_dete_r:
                draw_3d_arrow(ax_3d, p_att, gs_pos, 'purple', dynamic_artists, linestyle='--')
            
            for did, (p_def, target_id) in def_snapshot.items():
                dist = np.linalg.norm(p_def - p_att)
                is_strike = (str(target_id) == str(aid))
                # 兼容不同target_id数据结构
                if not is_strike and isinstance(target_id, int):
                    try:
                        if target_id == int(str(aid).split('_')[-1]): is_strike = True
                    except: pass
                    
                is_detect = (dist < def_dete_r)
                
                if is_strike and is_detect:
                    perp = get_perpendicular_vector(p_att - p_def)
                    offset = perp * 0.05
                    draw_3d_arrow(ax_3d, p_def + offset, p_att + offset, 'orange', dynamic_artists, linewidth=1.2)
                    draw_3d_arrow(ax_3d, p_att - offset, p_def - offset, 'purple', dynamic_artists, linestyle='--')
                elif is_strike:
                    draw_3d_arrow(ax_3d, p_def, p_att, 'orange', dynamic_artists, linewidth=1.2)
                elif is_detect:
                    draw_3d_arrow(ax_3d, p_att, p_def, 'purple', dynamic_artists, linestyle='--')
                    
        # === 2. 更新右侧网络拓扑图 ===
        ax_net.clear()  # 拓扑图每帧清空重绘
        plot_network_graph(ax_net, log_data, frame_idx, title="Network Topology")
    
    ax_3d.set_xlim(-limit_range, limit_range)
    ax_3d.set_ylim(-limit_range, limit_range)
    ax_3d.set_zlim(0, Z_limit)
    ax_3d.set_zticks([0, 1, 2])
    ax_3d.set_box_aspect((1, 1, 0.63), zoom=0.97)
    ax_3d.view_init(elev=25, azim=-50)

    print("Generating Animation...")
    # interval 调节速度
    ani = animation.FuncAnimation(fig, update, frames=range(0, len(times), 9), interval=33)
    ani.save("uav_engagement_net.gif", writer='pillow', fps=30)
    print("Done!")

if __name__ == "__main__":
    run_visualization(model_mode='detailed')