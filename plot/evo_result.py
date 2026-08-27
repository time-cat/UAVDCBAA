import numpy as np
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as patches 
from matplotlib.patches import ConnectionPatch
from matplotlib.gridspec import GridSpec
import os
from stl import mesh
import networkx as nx
from scipy.interpolate import splprep, splev
import matplotlib.image as mpimg

try:
    import fitz
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

# ==========================================
# 0. 画布与字体设置 (适配 IEEE)
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] =['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix' 
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 基础几何与平滑函数
# ==========================================
def get_rotation_matrix(theta, psi, phi):
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    
    R_z = np.array([[c_psi, -s_psi, 0],[s_psi, c_psi, 0], [0, 0, 1]])
    R_y = np.array([[c_th, 0, -s_th], [0, 1, 0], [s_th, 0, c_th]])
    R_x = np.array([[1, 0, 0],[0, c_phi, s_phi],[0, -s_phi, c_phi]])
    
    R_base = R_z @ R_y @ R_x
    R_fix = np.array([[-1,  0,  0], [ 0, -1,  0],[ 0,  0,  1]])
    return R_base @ R_fix

def load_uav_stl_model(filepath, scale=1.0):
    if not os.path.exists(filepath):
        return None
    plane_mesh = mesh.Mesh.from_file(filepath)
    return plane_mesh.vectors * scale

def generate_hemisphere(radius, center, resolution=30):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi / 2, resolution // 2)
    x = radius * np.outer(np.cos(u), np.sin(v)) + center[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + center[1]
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
    return x, y, z

def smooth_trajectory(hist_pts):
    """轨迹平滑：每5步采样并用3D样条插值"""
    if len(hist_pts) < 9:
        return np.array(hist_pts).T if len(hist_pts) > 0 else np.array([])
    
    sampled = hist_pts[::10]
    if hist_pts[-1] not in sampled:
        sampled.append(hist_pts[-1])
    sampled = np.array(sampled)
    
    if len(sampled) < 9: 
        return sampled.T
        
    try:
        tck, _ = splprep([sampled[:,0], sampled[:,1], sampled[:,2]], s=0.01, k=3)
        u_new = np.linspace(0, 1, max(30, len(sampled)*3))
        x_s, y_s, z_s = splev(u_new, tck)
        return np.vstack((x_s, y_s, z_s))
    except Exception:
        return np.array(hist_pts).T

def get_closest_frame(times, t_target):
    if not times: return 0
    return min(range(len(times)), key=lambda i: abs(times[i] - t_target))

def get_short_name(uid, group):
    """辅助函数：将 attacker_00 智能转换为 A0 以优化图表显示效果"""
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
# 2. 上层左侧：3D局部交战场景
# ==========================================
def plot_3d_scenario(ax, log_data, t_start, t_end, base_vectors):
    times = log_data['time']
    frame_start = get_closest_frame(times, t_start)
    frame_end = get_closest_frame(times, t_end)
    
    gs_pos =[0, 0, 0] 
    gs_dete_r = 2.5
    target_r = 1.0
    limit_range = 2.8  
    Z_SHRINK_RATIO = 0.9

    attackers_data = log_data.get('attackers', {})
    defenders_data = log_data.get('defenders', {})

    ax.set_proj_type('persp', focal_length=0.55)
    
    hx_d, hy_d, hz_d = generate_hemisphere(gs_dete_r, gs_pos, resolution=30)
    ax.plot_surface(hx_d, hy_d, hz_d, color='blue', edgecolor='gray', alpha=0.11, linewidth=0.018, antialiased=True)
    ax.scatter([gs_pos[0]],[gs_pos[1]], [gs_pos[2]], color='blue', marker='*', s=60, alpha=0.8, label="Ground Station")

    theta_circle = np.linspace(0, 2*np.pi, 100)
    cx, cy = gs_pos[0] + target_r * np.cos(theta_circle), gs_pos[1] + target_r * np.sin(theta_circle)
    cz = np.full_like(theta_circle, gs_pos[2])
    ax.add_collection3d(Poly3DCollection([list(zip(cx, cy, cz))], facecolors='gray', edgecolors='black', linewidths=0.5, alpha=0.2))

    # 1. 绘制半球边缘圆环
    circle_x = gs_pos[0] + gs_dete_r * np.cos(theta_circle)
    circle_y = gs_pos[1] + gs_dete_r * np.sin(theta_circle)
    circle_z = np.full_like(theta_circle, gs_pos[2])
    ax.plot(circle_x, circle_y, circle_z, color='black', linewidth=0.7, alpha=0.7, zorder=3)
    # 2. 绘制三个半径箭头 (R_s^c, R_s^d, R_s^w)
    gs_comm_r = 2.5  # 补充未定义的通信半径 (通常与探测半径一致或按需修改)
    # 设定投影角度 (Azimuth 方位角)，将目标区域箭头与其他两个错开以免文字重叠
    angle_c_azimuth = -np.pi / 2    # 指向 X 轴正方向
    angle_d_azimuth = -np.pi / 2    # 指向 X 轴正方向
    angle_w_azimuth = np.pi / 6     # 指向侧面，专门给目标区域(R_s^w)用
    # 设定 Z 轴方向的仰角 (Elevation)
    angle_c_elev = 0                 # 贴着地面
    angle_d_elev = np.pi / 3         # 60度仰角指向半空
    angle_w_elev = 0                 # 目标区域圆面在地面，仰角为 0
    rc_x = gs_comm_r * np.cos(angle_c_elev) * np.cos(angle_c_azimuth)
    rc_y = gs_comm_r * np.cos(angle_c_elev) * np.sin(angle_c_azimuth)
    rc_z = gs_comm_r * np.sin(angle_c_elev)
    rd_x = gs_dete_r * np.cos(angle_d_elev) * np.cos(angle_d_azimuth)
    rd_y = gs_dete_r * np.cos(angle_d_elev) * np.sin(angle_d_azimuth)
    rd_z = gs_dete_r * np.sin(angle_d_elev)
    rw_x = target_r * np.cos(angle_w_elev) * np.cos(angle_w_azimuth)
    rw_y = target_r * np.cos(angle_w_elev) * np.sin(angle_w_azimuth)
    rw_z = target_r * np.sin(angle_w_elev)
    # ---- 绘制 R_s^c 箭头 ----
    ax.quiver(gs_pos[0], gs_pos[1], gs_pos[2], rc_x, rc_y, rc_z, 
              color='black', linestyle='-', linewidth=1.0, arrow_length_ratio=0.1, zorder=4)
    ax.text(gs_pos[0] + rc_x * 0.7 + 0.7, gs_pos[1] + rc_y * 0.8, gs_pos[2] + rc_z * 0.5 + 0.2, 
            r'$R_s^c$', color='black', fontsize=11, fontweight='bold', zorder=5)
    # ---- 绘制 R_s^d 箭头 ----
    ax.quiver(gs_pos[0], gs_pos[1], gs_pos[2], rd_x, rd_y, rd_z, 
              color='black', linestyle='-', linewidth=1.0, arrow_length_ratio=0.1, zorder=4)
    ax.text(gs_pos[0] + rd_x * 0.95 + 0.05, gs_pos[1] + rd_y * 0.87, gs_pos[2] + rd_z * 0.9, 
            r'$R_s^d$', color='black', fontsize=11, fontweight='bold', zorder=5)
    # ---- 绘制 R_s^w 箭头 ----
    ax.quiver(gs_pos[0], gs_pos[1], gs_pos[2], rw_x, rw_y, rw_z, 
              color='black', linestyle='-', linewidth=1.0, arrow_length_ratio=0.1, zorder=4) # 长度较短，适当增大箭头比例
    ax.text(gs_pos[0] + rw_x * 1.2, gs_pos[1] + rw_y * 0.9, gs_pos[2] + rw_z * 0.7, 
            r'$R_s^w$', color='black', fontsize=11, fontweight='bold', zorder=5)
    
    def draw_agents_and_traj(agent_ids, data_source, color, group_name):
        for uid in agent_ids:
            if 'gs' in str(uid).lower(): continue # 排除自身作为agent处理的地面站(已单独画出)
            
            data_list = data_source[uid]
            if not data_list or frame_end >= len(data_list): continue
            
            last_alive_idx = frame_start
            for f in range(frame_start, frame_end + 1):
                if data_list[f].get('alive', False): last_alive_idx = f
                else: break
            
            hist_pts =[]
            for f in range(frame_start, last_alive_idx + 1):
                pos = data_list[f]['state'][0:3] * 0.001
                pos[2] *= Z_SHRINK_RATIO
                hist_pts.append(list(pos))
            
            if len(hist_pts) > 1:
                traj_smooth = smooth_trajectory(hist_pts)
                if traj_smooth.size > 0:
                    ax.plot(traj_smooth[0,:], traj_smooth[1,:], traj_smooth[2,:], color=color, linewidth=1.2, alpha=0.6)
            
            record = data_list[last_alive_idx]
            pos = record['state'][0:3] * 0.001
            pos[2] *= Z_SHRINK_RATIO
            theta, psi, phi = record['state'][4], record['state'][5], record['state'][6]
            
            if base_vectors is not None:
                R = get_rotation_matrix(theta, psi, phi)
                rotated_verts = (R @ base_vectors.reshape(-1, 3).T).T + pos
                poly = Poly3DCollection(rotated_verts.reshape(-1, 3, 3), alpha=0.9 if record.get('alive', False) else 0.4)
                poly.set_facecolor(color if record.get('alive', False) else 'gray')
                poly.set_edgecolor('black'); poly.set_linewidth(0.1)
                ax.add_collection3d(poly)
            else:
                ax.scatter(pos[0], pos[1], pos[2], color=color if record.get('alive', False) else 'gray', s=25)
            
            if record.get('alive', False):
                short_name = get_short_name(uid, group_name)
                ax.text(pos[0], pos[1], pos[2]+0.1, short_name, color=color, fontsize=6)

    draw_agents_and_traj(sorted(attackers_data.keys()), attackers_data, 'red', 'attackers')
    draw_agents_and_traj(sorted(defenders_data.keys()), defenders_data, 'blue', 'defenders')

    ax.set_xlim(-limit_range, limit_range)
    ax.set_ylim(-limit_range, limit_range)
    ax.set_zlim(0, 2.8)
    ax.set_zticks([0, 1, 2])
    ax.set_box_aspect((1, 1, 0.63))
    ax.view_init(elev=25, azim=-50)
    ax.set_title(f"Local Zoom-in Trajectory ({t_start}s - {t_end}s)", fontweight='bold', y=0.955)
    # 2. 三个背景面设置为纯白色，同时完全隐藏自带的边框和主线 (防止自带渲染Bug导致粗细不均)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor('none')  
        axis.line.set_color('none')      

    # 3. 完美控制你要求的 9 根粗黑边框线 (通过空间坐标精确绘制，彻底解决Bug)
    L = limit_range
    Z = 2.8
    kw = {'color': 'black', 'linewidth': 1.3, 'zorder': 10}
    # 3.1 xy 平面中的四根底面线 (刚好形成一个长方形)
    ax.plot([-L, L], [-L, -L], [0, 0], **kw)
    ax.plot([L, L], [-L, L], [0, 0], **kw)
    ax.plot([L, -L], [L, L], [0, 0], **kw)
    ax.plot([-L, -L], [L, -L], [0, 0], **kw)
    # 3.2 与 z 轴平行的三根垂直线 (左侧、中后、右侧)
    ax.plot([-L, -L], [-L, -L], [0, Z], **kw)  
    ax.plot([-L, -L], [L, L],[0, Z], **kw)    
    ax.plot([L, L], [L, L],[0, Z], **kw)      
    # 3.3 最上面与 xy 平面平行的 2 根顶部线 (构成顶部的背部夹角)
    ax.plot([-L, -L], [-L, L], [Z, Z], **kw)
    ax.plot([-L, L], [L, L],[Z, Z], **kw)
    grid_style = {'linewidth': 1.0, 'color': (0.5, 0.5, 0.5, 0.5), 'linestyle': '--'}
    ax.xaxis._axinfo["grid"].update(grid_style)
    ax.yaxis._axinfo["grid"].update(grid_style)
    ax.zaxis._axinfo["grid"].update(grid_style)
    ax.tick_params(axis='x', which='major', pad=-2.9)
    ax.tick_params(axis='y', which='major', pad=-2.9)
    ax.tick_params(axis='z', which='major', pad=-1.6)

# ==========================================
# 3. 上层右侧：拓扑网络图
# ==========================================
def plot_network_graph(ax, log_data, t_target, title):
    times = log_data['time']
    frame_idx = get_closest_frame(times, t_target)
    
    gs_comm_r, gs_dete_r = 2.5, 2.5
    def_comm_r, def_dete_r = 1.4, 1.2
    
    G = nx.MultiDiGraph()
    
    # ==========================================
    # 1. 载入节点，提取真实的物理位置 (phys_pos) 用于连线计算
    # ==========================================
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
    
    # ==========================================
    # 2. 根据物理位置 (phys_pos) 计算真实的拓扑边
    # ==========================================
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

    # ==========================================
    # 3. 几何重排布 (draw_pos) - 2+2+1 分层阵列排布
    # ==========================================
    draw_pos = {}
    
    atts =[n for n, d in G.nodes(data=True) if d['group'] == 'attackers']
    defs =[n for n, d in G.nodes(data=True) if d['group'] == 'defenders']
    
    # 按照ID顺序排序，保证 0-7 在第一行，8-15 在第二行
    def sort_key(name):
        try: return int(str(name).split('_')[-1])
        except ValueError: return str(name)
    atts.sort(key=sort_key)
    defs.sort(key=sort_key)
    
    # 核心：自动折行算法 (每 chunk_size 个换一行)
    def assign_chunk_layout(nodes, y_base, y_step, chunk_size=8):
        spacing = 1.0  # 节点水平间距
        for i, node in enumerate(nodes):
            row_idx = i // chunk_size
            col_idx = i % chunk_size
            
            # 计算当前行实际有多少个节点（让不足8个的行也能居中对齐）
            nodes_in_this_row = min(chunk_size, len(nodes) - row_idx * chunk_size)
            start_x = -(nodes_in_this_row - 1) * spacing / 2.0
            
            x_val = start_x + col_idx * spacing
            y_val = y_base + row_idx * y_step
            draw_pos[node] = (x_val, y_val)

    # (1) 地面站：在最底层 
    draw_pos["GS"] = (0, -1.2)
    # (2) 防御方：中层，起始高度 -0.5，组内行间距 0.65
    assign_chunk_layout(defs, y_base=-0.5, y_step=0.7, chunk_size=8)
    # (3) 进攻方：上层，起始高度 1.0，组内行间距 0.65
    assign_chunk_layout(atts, y_base=1.0, y_step=0.7, chunk_size=8)

    # ==========================================
    # 4. 绘图渲染
    # ==========================================
    ax.set_title(title, fontweight='bold', y=0.895)
    ax.axis('off')
    
    alive_atts =[n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='attackers' and d['alive']]
    dead_atts  =[n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='attackers' and not d['alive']]
    alive_defs =[n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='defenders' and d['alive']]
    dead_defs  =[n for n, d in G.nodes(data=True) if n!="GS" and d['group']=='defenders' and not d['alive']]
    
    nx.draw_networkx_nodes(G, draw_pos, nodelist=["GS"], ax=ax, node_size=380, node_color='black', node_shape='*')
    nx.draw_networkx_nodes(G, draw_pos, nodelist=alive_atts, ax=ax, node_size=170, node_color='red', node_shape='o', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=dead_atts, ax=ax, node_size=190, node_color='gray', node_shape='X', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=alive_defs, ax=ax, node_size=170, node_color='blue', node_shape='o', alpha=0.9)
    nx.draw_networkx_nodes(G, draw_pos, nodelist=dead_defs, ax=ax, node_size=190, node_color='gray', node_shape='X', alpha=0.9)
    
    labels_dict = {n: (n if n == "GS" else d['short_name']) for n, d in G.nodes(data=True)}
    nx.draw_networkx_labels(G, draw_pos, labels=labels_dict, ax=ax, font_size=6, font_color='white')
    
    edges = G.edges(data=True)
    colors = [data['color'] for u, v, data in edges]
    
    # 使用弧线 (arc3) 绘制，防止跨层连线穿过中间的节点
    nx.draw_networkx_edges(G, draw_pos, ax=ax, edge_color=colors, arrows=True, arrowsize=7, 
                           connectionstyle="arc3,rad=0.15", alpha=0.6, width=1.0)
    
    # 留出更宽裕的边缘空白，防止两侧的节点或连线被裁剪
    # 1. X轴依然可以使用 margins 保持对称的左右留白
    ax.margins(x=0.12) 
    # 2. 让 Matplotlib 先根据节点自动计算当前的 Y 轴范围
    ax.autoscale_view() 
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    # 3. 精确定义上、下方向的留白比例 (例如：下方留白 1.8%，上方留白 4.5%)
    pad_bottom = 0.026
    pad_top = 0.045
    ax.set_ylim(y_min - pad_bottom * y_range, y_max + pad_top * y_range)

# ==========================================
# 4. 主函数与图表组装
# ==========================================
def main():
    data_file = "simulation_data_4_1.pkl"
    stl_filepath = "plot/plane_simplified.stl"
    img1_path = "model_render_.png"
    dynamic_pdf_path = "dynamic_model_.pdf" 
    
    if not os.path.exists(data_file):
        print(f"Warning: Data file {data_file} not found. Ensure it is in the path.")
        return
    with open(data_file, 'rb') as f:
        log_data = pickle.load(f)

    base_vectors = load_uav_stl_model(stl_filepath, scale=0.0015) 

    fig = plt.figure(figsize=(15, 10))
    gs_main = GridSpec(2, 1, height_ratios=[1, 0.65], hspace=-0.07)
    # 2. 上层：使用 subgridspec 独立分为3个子图。
    # width_ratios 控制宽度比例：原来相当于 [2.0, 1.0, 1.0]。
    # 现在改为 [1.3, 1.0, 1.0] (意味着3D图变窄，右边两个拓扑图变宽，且保持一致)
    gs_top = gs_main[0].subgridspec(1, 4, width_ratios=[1.5, 0.08, 1.0, 1.0], wspace=0.0)
    ax_3d = fig.add_subplot(gs_top[0], projection='3d')
    ax_net1 = fig.add_subplot(gs_top[2])
    ax_net2 = fig.add_subplot(gs_top[3])
    # 3. 下层：使用 subgridspec 独立分为2个子图，视觉宽度比例
    gs_bot = gs_main[1].subgridspec(1, 3, width_ratios=[2.0, 1.12, 0.02], wspace=0.07)
    ax_img1 = fig.add_subplot(gs_bot[0]) # 依然占据第一格
    ax_img2 = fig.add_subplot(gs_bot[1]) # 依然占据第二格，但因为有了第三格，它整体左移了

    print("Plotting 3D Trajectories...")
    plot_3d_scenario(ax_3d, log_data, t_start=45, t_end=70, base_vectors=base_vectors)
    
    print("Plotting Network Graphs...")
    plot_network_graph(ax_net1, log_data, t_target=45, title="Network Topology (T = 45s)")
    plot_network_graph(ax_net2, log_data, t_target=70, title="Network Topology (T = 70s)")

    def setup_image_axis(ax, img_path, title, linestyle, is_placeholder=False):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(1.7)
            spine.set_color('black')
            spine.set_visible(True)
            spine.set_linestyle(linestyle) # <--- 设置边框样式
        if is_placeholder:
            # 只留边框，不渲染任何图像内容
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            return
        ax.text(0.04, 0.94, title, 
            transform=ax.transAxes, 
            fontweight='bold', 
            fontsize=14,         # 可以根据需要调整字号
            va='top',            # 垂直对齐方式：顶部
            ha='left',           # 水平对齐方式：左侧
            zorder=20,           # 确保文字在图像上方
        )
        if os.path.exists(img_path):
            img = mpimg.imread(img_path)
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, f"[Missing Image]\n{img_path}", ha='center', va='center', fontsize=12)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

    setup_image_axis(ax_img1, img1_path, "Multi-UAV Engagement Detail (65s - 70s)", linestyle='solid')
    setup_image_axis(ax_img2, "", "Single UAV Dynamic Model", linestyle=(0, (4, 4)), is_placeholder=True)

    fig.canvas.draw()
    
    rect_x1, rect_y1 = 0.64, 0.46
    rect_3d = patches.Rectangle((rect_x1, rect_y1), 0.05, 0.05, fill=False, color='red', transform=ax_3d.transAxes, lw=1.5, zorder=10)
    fig.add_artist(rect_3d) 
    con1 = ConnectionPatch(xyA=(rect_x1, rect_y1), xyB=(0, 1), coordsA="axes fraction", coordsB="axes fraction", 
                           axesA=ax_3d, axesB=ax_img1, color="red", lw=1.0, linestyle=(0, (5, 5)))
    con2 = ConnectionPatch(xyA=(rect_x1+0.04, rect_y1), xyB=(1, 1), coordsA="axes fraction", coordsB="axes fraction", 
                           axesA=ax_3d, axesB=ax_img1, color="red", lw=1.0, linestyle=(0, (5, 5)))
    fig.add_artist(con1)
    fig.add_artist(con2)

    rect_x2, rect_y2 = 0.736, 0.711
    rect_img1 = patches.Rectangle((rect_x2, rect_y2), 0.09, 0.23, fill=False, color='red', transform=ax_img1.transAxes, lw=1.5, zorder=10)
    ax_img1.add_patch(rect_img1)
    con3 = ConnectionPatch(xyA=(rect_x2+0.09, rect_y2), xyB=(0, 0), coordsA="axes fraction", coordsB="axes fraction", 
                           axesA=ax_img1, axesB=ax_img2, color="red", lw=1.0, linestyle=(0, (5, 5)))
    con4 = ConnectionPatch(xyA=(rect_x2+0.09, rect_y2+0.23), xyB=(0, 1), coordsA="axes fraction", coordsB="axes fraction", 
                           axesA=ax_img1, axesB=ax_img2, color="red", lw=1.0, linestyle=(0, (5, 5)))
    fig.add_artist(con3)
    fig.add_artist(con4)

    # 插入上层子图之间的分隔虚线
    # 在 ax_net1 的左侧画线（分隔 3D图 和 第一个拓扑图）
    sep_line1 = ConnectionPatch(xyA=(0.03, 0.08), xyB=(0.03, 0.92), 
                                coordsA="axes fraction", coordsB="axes fraction", 
                                axesA=ax_net1, axesB=ax_net1, 
                                color="gray", lw=1.7, linestyle=(0, (5, 5)), alpha=0.9)
    fig.add_artist(sep_line1)
    # 在 ax_net2 的左侧画线（分隔 第一个拓扑图 和 第二个拓扑图）
    sep_line2 = ConnectionPatch(xyA=(0, 0.08), xyB=(0, 0.92), 
                                coordsA="axes fraction", coordsB="axes fraction", 
                                axesA=ax_net2, axesB=ax_net2, 
                                color="gray", lw=1.7, linestyle=(0, (5, 5)), alpha=0.9)
    fig.add_artist(sep_line2)

    legend_elements =[
        Line2D([0], [0], color='red', lw=3.0, label='Attacker'),
        Line2D([0], [0], color='blue', lw=3.0, label='Defender'),
        Line2D([0], [0], marker='X', color='gray', linestyle='None', markersize=10, label='Dead UAV'),
        Line2D([0],[0], marker='*', color='w', markerfacecolor='black', markersize=15, label='Ground Station'),
        Line2D([0], [0], color='green', linestyle='-', lw=1.8, label='Comm. Edge'),   
        Line2D([0], [0], color='purple', linestyle='-', lw=1.8, label='Detect Edge'), 
        Line2D([0],[0], color='orange', linestyle='-', lw=1.8, label='Strike Edge')  
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=7, fontsize=11, bbox_to_anchor=(0.52, 0.89))

    save_path = "evo_result.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight', dpi=300)
    print(f"Saved base figure to {save_path}")

    # ==========================================
    # 5. 精确计算坐标并完成 PDF 矢量图层拼接
    # ==========================================
    final_save_path = "evo_result_.pdf"
    
    if HAS_FITZ:
        if os.path.exists(dynamic_pdf_path):
            print(f"Stitching {dynamic_pdf_path} into the main plot...")
            # 计算 Matplotlib bbox_inches='tight' 之后的真实包围盒
            renderer = fig.canvas.get_renderer()
            
            # 获取 ax_img2 在当前像素画布中的位置，转为英寸
            bbox_img2 = ax_img2.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
            # 获取被 bbox_inches='tight' 裁切后的整个画面的基准英寸
            tight_bbox = fig.get_tightbbox(renderer)
            
            # 以 PDF point 为单位计算 (1 inch = 72 points)
            # PyMuPDF 坐标系：原点在左上角，(x0, y0, x1, y1)
            ax_x0 = (bbox_img2.x0 - tight_bbox.x0) * 72 + 7.8
            ax_x1 = (bbox_img2.x1 - tight_bbox.x0) * 72 + 7.8
            pdf_total_height = tight_bbox.height * 72
            # Matplotlib y是底部起，需翻转成从顶部起
            ax_y0_bottom_rel = (bbox_img2.y0 - tight_bbox.y0) * 72
            ax_y1_bottom_rel = (bbox_img2.y1 - tight_bbox.y0) * 72
            py_y0 = pdf_total_height - ax_y1_bottom_rel + 7.2
            py_y1 = pdf_total_height - ax_y0_bottom_rel + 7.2
            
            # 设置微小边距，防止遮挡黑框线(3点大约对应边框粗细)
            margin = 1
            rect_coords = (ax_x0 + margin, py_y0 + margin, ax_x1 - margin, py_y1 - margin)
            
            # 开始用 fitz 打开并操作 PDF
            main_doc = fitz.open(save_path)
            main_page = main_doc[0]
            
            insert_doc = fitz.open(dynamic_pdf_path)
            rect = fitz.Rect(*rect_coords)
            
            # 把 PPT 的动态模型 PDF 按比例完美镶嵌至 rect 区域
            main_page.show_pdf_page(rect, insert_doc, 0)
            # 计算文字在 PDF 页面上的绝对坐标
            # ax_x0, py_y0 是方框左上角的坐标，我们往右下偏移一点点
            text_x = ax_x0 + 12  # 向右偏移
            text_y = py_y0 + 17  # 向下偏移 (取决于字号)
            main_page.insert_text(
                fitz.Point(text_x, text_y), 
                "Single UAV Dynamic Model", # 你的标题内容
                fontsize=13, 
                fontname="times-bold",       # 对应 Times New Roman 加粗
                color=(0, 0, 0)              # 黑色
            )
            main_doc.save(final_save_path)
            main_doc.close()
            insert_doc.close()
            print(f"[Success] Vector PDF successfully generated: {final_save_path}")
        else:
            print(f"Warning: {dynamic_pdf_path} not found. Skipped PDF stitching.")
    else:
        print("Warning: PyMuPDF (fitz) module missing. Cannot stitch PDF. Please install via 'pip install pymupdf'.")


if __name__ == '__main__':
    main()