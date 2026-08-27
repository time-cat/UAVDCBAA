import numpy as np
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as patches 
from matplotlib.gridspec import GridSpec
import os
from stl import mesh  # 需要安装 numpy-stl (pip install numpy-stl)

# ==========================================
# 0. 画布与字体设置 (严格保持与 compare_example.py 一致)
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix' 
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 辅助几何与数学函数
# ==========================================
def get_rotation_matrix(theta, psi, phi):
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    c_phi, s_phi = np.cos(phi), np.sin(phi)

    R_z = np.array([[c_psi, -s_psi, 0],[s_psi,  c_psi, 0],[0,          0, 1]])
    R_y = np.array([[c_th,  0, s_th],[0,     1,    0],[-s_th, 0, c_th]])
    R_x = np.array([[1,     0,      0],[0, c_phi, -s_phi],[0, s_phi,  c_phi]])
    return R_z @ R_y @ R_x

def load_uav_stl_model(filepath, scale=1.0):
    """读取外部 STL 模型并缩放"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到模型文件: {filepath}。请检查路径。")
    plane_mesh = mesh.Mesh.from_file(filepath)
    # plane_mesh.vectors 的 shape 是 (N, 3, 3)，N是三角面片的数量
    return plane_mesh.vectors * scale

def generate_hemisphere(radius, center, resolution=30):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi / 2, resolution // 2)
    x = radius * np.outer(np.cos(u), np.sin(v)) + center[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + center[1]
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
    return x, y, z

# ==========================================
# 2. 初始帧绘制逻辑
# ==========================================
def plot_frame_zero(ax, log_data, title_text, base_vectors):
    # 固定读取初始时刻
    frame_idx = 0

    gs_pos =[0, 0, 0] 
    gs_dete_r = 2.5
    gs_comm_r = 2.5
    limit_range = 2.8  
    Z_SHRINK_RATIO = 0.75

    def_comm_r = 1.4  
    def_dete_r = 1.2  
    target_r = 1.0
    
    attackers_data = log_data['attackers']
    defenders_data = log_data['defenders']    
    att_ids = sorted(attackers_data.keys())
    def_ids = sorted(defenders_data.keys())
    
    # 绘制地面站半球与核心
    hx_d, hy_d, hz_d = generate_hemisphere(gs_dete_r, gs_pos, resolution=30)
    ax.plot_surface(hx_d, hy_d, hz_d, color='blue', edgecolor='gray', alpha=0.12, rstride=1, cstride=1, linewidth=0.016, antialiased=True)
    ax.scatter([gs_pos[0]], [gs_pos[1]],[gs_pos[2]], color='blue', marker='*', s=50, alpha=0.7)

    # 绘制 XY 平面边缘圆环与半径箭头
    # 1. 边缘圆环
    theta_circle = np.linspace(0, 2*np.pi, 100)
    circle_x = gs_pos[0] + gs_dete_r * np.cos(theta_circle)
    circle_y = gs_pos[1] + gs_dete_r * np.sin(theta_circle)
    circle_z = np.full_like(theta_circle, gs_pos[2])
    ax.plot(circle_x, circle_y, circle_z, color='black', linewidth=0.5, linestyle='-', alpha=0.7, zorder=3)
    # 2. 目标区域圆面 (透明灰)
    circle_x_target = gs_pos[0] + target_r * np.cos(theta_circle)
    circle_y_target = gs_pos[1] + target_r * np.sin(theta_circle)
    circle_z_target = np.full_like(theta_circle, gs_pos[2])
    verts =[list(zip(circle_x_target, circle_y_target, circle_z_target))]
    target_surface = Poly3DCollection(verts, facecolors='gray', edgecolors='none', linewidths=0.5, alpha=0.3, zorder=2)
    ax.add_collection3d(target_surface)

    # 2. 两个半径箭头 (R_s^c, R_s^d) - 指向半空并调整样式
    # 设定 XY 平面上的投影角度 (方位角 Azimuth)
    angle_c_azimuth = 0     # -45度方向
    angle_d_azimuth = 0     # -22.5度方向
    # 设定 Z 轴方向的仰角 (Elevation)
    angle_c_elev = 0                 # 30度仰角指向半空
    angle_d_elev = np.pi / 3         # 45度仰角指向半空
    # 运用球坐标公式计算 X, Y, Z 分量，确保箭头终点刚好落在半球体表面
    rc_x = gs_comm_r * np.cos(angle_c_elev) * np.cos(angle_c_azimuth)
    rc_y = gs_comm_r * np.cos(angle_c_elev) * np.sin(angle_c_azimuth)
    rc_z = gs_comm_r * np.sin(angle_c_elev)
    rd_x = gs_dete_r * np.cos(angle_d_elev) * np.cos(angle_d_azimuth)
    rd_y = gs_dete_r * np.cos(angle_d_elev) * np.sin(angle_d_azimuth)
    rd_z = gs_dete_r * np.sin(angle_d_elev)
    # ---- 绘制 R_s^c 箭头 ----
    # 样式调整：加粗 (linewidth=1.5)、变虚线 (linestyle='--')、放大箭头头部 (arrow_length_ratio=0.15)
    ax.quiver(gs_pos[0], gs_pos[1], gs_pos[2], 
              rc_x, rc_y, rc_z, 
              color='black', linestyle='-', linewidth=1.0, arrow_length_ratio=0.1, zorder=4)
    # 文字位置：放在箭头长度的 55% 处，并在 Z 轴稍微抬高 0.1 以防被线挡住
    ax.text(gs_pos[0] + rc_x * 0.7, gs_pos[1] + rc_y * 0.7, gs_pos[2] + rc_z * 0.55 + 0.1, 
            r'$R_s^c$', color='black', fontsize=11, fontweight='bold', zorder=5)
    # ---- 绘制 R_s^d 箭头 ----
    # 样式调整：实线 (缺省为实线)、使用稍长一点的箭头头部 (arrow_length_ratio=0.12)
    ax.quiver(gs_pos[0], gs_pos[1], gs_pos[2], 
              rd_x, rd_y, rd_z, 
              color='black', linestyle='-', linewidth=1.0, arrow_length_ratio=0.1, zorder=4)
    ax.text(gs_pos[0] + rd_x * 0.95, gs_pos[1] + rd_y * 0.87, gs_pos[2] + rd_z * 0.77, 
            r'$R_s^d$', color='black', fontsize=11, fontweight='bold', zorder=5)
    
    def draw_agents(agent_ids, data_source, color):
        alive_positions = {}
        for uid in agent_ids:
            data_list = data_source[uid]
            if not data_list: continue
            record = data_list[frame_idx]
            if record['alive']:
                state = record['state'] 
                pos, theta, psi, phi = state[0:3]*0.001, state[4], state[5], state[6]
                pos[2] = pos[2] * Z_SHRINK_RATIO
                alive_positions[uid] = pos
                
                # 获取旋转矩阵
                R = get_rotation_matrix(theta, psi, phi)                
                
                # 将 STL 模型进行旋转与平移
                flatted_verts = base_vectors.reshape(-1, 3)
                rotated_verts = (R @ flatted_verts.T).T
                translated_verts = rotated_verts + pos
                verts_list = translated_verts.reshape(-1, 3, 3)
                
                poly = Poly3DCollection(verts_list, alpha=0.8)
                poly.set_facecolor(color)
                
                poly.set_edgecolor('black')
                poly.set_linewidth(0.05) 
                
                ax.add_collection3d(poly)
        return alive_positions

    # 1) 绘制无人机实体
    att_pos_dict = draw_agents(att_ids, attackers_data, 'red')
    def_pos_dict = draw_agents(def_ids, defenders_data, 'blue')

    # 2) 绘制攻击目标 (Target) - 修改为小黑点
    metadata = log_data.get('metadata', {})
    for uid, meta in metadata.items():
        if meta.get('role') == 'attacker' and 'target_pos' in meta:
            target_pos = meta['target_pos'] * 0.001 # 转换为km
            target_pos[2] *= Z_SHRINK_RATIO
            # s=20 为小黑点 target
            ax.scatter(target_pos[0], target_pos[1], target_pos[2], 
                       color='black', marker='o', s=2, alpha=0.7, zorder=1)

    # 3) 绘制边辅助函数
    def draw_3d_arrow(ax, p_from, p_to, color, linestyle='--', linewidth=0.4, alpha=0.55, head_length=0.09):
        vec = p_to - p_from
        p_s, p_e = p_from + 0.16 * vec, p_from + 0.84 * vec
        dist = np.linalg.norm(vec)
        if dist < 1e-5: return
        ax.plot([p_s[0], p_e[0]], [p_s[1], p_e[1]],[p_s[2], p_e[2]], 
                color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha)
        u, v, w = vec / dist
        head_pos = p_from + vec * 0.87
        start_head = head_pos - np.array([u, v, w]) * head_length
        ax.quiver(start_head[0], start_head[1], start_head[2],
                  u, v, w, length=head_length, normalize=True,
                  color=color, alpha=alpha, arrow_length_ratio=1.0, linewidth=linewidth)

    # 4) 绘制通信边 (Comm Edge)
    def_uids = list(def_pos_dict.keys())
    for i in range(len(def_uids)):
        for j in range(i + 1, len(def_uids)):
            p1 = def_pos_dict[def_uids[i]]
            p2 = def_pos_dict[def_uids[j]]
            if np.linalg.norm(p1 - p2) < def_comm_r:
                draw_3d_arrow(ax, p1, p2, color='green')
                draw_3d_arrow(ax, p2, p1, color='green')
                
    # Def <-> GS 通信
    for p in def_pos_dict.values():
        dist_gs = np.linalg.norm(p - gs_pos)
        if dist_gs < gs_comm_r:
            draw_3d_arrow(ax, gs_pos, p, color='green')
        if dist_gs < def_comm_r:
            draw_3d_arrow(ax, p, gs_pos, color='green')

    # 5) 绘制侦察边 (Detection Edge)
    for att_id, att_pos in att_pos_dict.items():
        if np.linalg.norm(att_pos - gs_pos) < gs_dete_r:
            draw_3d_arrow(ax, att_pos, gs_pos, color='purple')
        for def_id, def_pos in def_pos_dict.items():
            if np.linalg.norm(def_pos - att_pos) < def_dete_r:
                draw_3d_arrow(ax, att_pos, def_pos, color='purple')

    # ==== 坐标与视角设定 ====
    ax.set_xlim(-limit_range, limit_range)
    ax.set_ylim(-limit_range, limit_range)
    ax.set_zlim(0, 2.8)
    ax.set_box_aspect((1, 1, 0.58))
    ax.set_proj_type('ortho') 
    ax.view_init(elev=32, azim=-34)

    # # 设置刻度：从 -6 到 6，每隔 2 个单位一个网格（可根据需要调整步长）
    # 定义刻度：每 60 度一个点
    ticks = [-2.8, -1.4, 0, 1.4, 2.8]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_yticklabels([str(t) if t != -2.8 else "" for t in ticks])

    ax.set_zticks([1.4, 2.8])
    
    ax.tick_params(axis='both', which='major', labelsize=11, pad=0.0)
    
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    grid_style = {'linewidth': 0.65, 'color': (0.5, 0.5, 0.5, 0.6)}
    ax.xaxis._axinfo["grid"].update(grid_style)
    ax.yaxis._axinfo["grid"].update(grid_style)
    ax.zaxis._axinfo["grid"].update(grid_style)
    ax.grid(True)

    ax.set_title(title_text, y=1.025, fontsize=14, fontweight='bold')

# ==========================================
# 3. 组装矩阵大图主函数
# ==========================================
def main():
    scenarios =[
        ("simulation_data_line_ring.pkl", "Line Attack vs. Ring Defend"),
        ("simulation_data_line_dome.pkl", "Line Attack vs. Dome Defend"),
        ("simulation_data_grid_ring.pkl", "Grid Attack vs. Ring Defend"),
        ("simulation_data_grid_dome.pkl", "Grid Attack vs. Dome Defend")
    ]
    
    # 调整 UAV_VIS_SCALE 使其适合场景比例 
    UAV_VIS_SCALE = 0.0015
    stl_filepath = 'plot/plane_simplified.stl'  
    
    try:
        base_vectors = load_uav_stl_model(stl_filepath, UAV_VIS_SCALE)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    
    # 画布大小设定为 9x9
    fig = plt.figure(figsize=(9, 9)) 
    plt.subplots_adjust(left=0.02, right=0.98, bottom=0.05, top=0.90, wspace=0.00, hspace=-0.02)
    gs = GridSpec(2, 2)
    
    print("Loading data and generating initialization diagrams...")
    for idx, (file_path, title) in enumerate(scenarios):
        row = idx // 2
        col = idx % 2
        ax_3d = fig.add_subplot(gs[row, col], projection='3d')
        
        if not os.path.exists(file_path):
            if os.path.exists("../" + file_path):
                file_path = "../" + file_path
            else:
                print(f"Warning: File {file_path} not found.")
                ax_3d.axis('off')
                ax_3d.set_title(title + "\n[Data Missing]", y=0.1)
                continue
                
        with open(file_path, 'rb') as f:
            log_data = pickle.load(f)
            plot_frame_zero(ax_3d, log_data, title, base_vectors)

    # ==== 图例：包含 Target (已变更为小黑点) ====
    legend_elements = [
        Line2D([0], [0], color='red', lw=3.0, label='Attacker UAV'),
        Line2D([0], [0], color='blue', lw=3.0, label='Defender UAV'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', markersize=15, label='Ground Station'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='black', markersize=12, label='Attacker Target'),
        Line2D([0], [0], color='green', linestyle='--', lw=1.5, label='Comm Edge'),   
        Line2D([0], [0], color='purple', linestyle='--', lw=1.5, label='Detect Edge'), 
    ]
    
    fig.legend(handles=legend_elements, loc='upper center', ncol=3, fontsize=13, bbox_to_anchor=(0.5, 0.99))

    save_path = "formation_config.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight', dpi=300)
    print(f"Saved figure to {save_path}")

if __name__ == '__main__':
    main()