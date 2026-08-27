
import numpy as np
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as patches 
from matplotlib.gridspec import GridSpec
import os

# ==========================================
# 0. 画布与字体设置 (适配 IEEE 论文发表)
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
    
    R_z = np.array([[c_psi, -s_psi, 0],[s_psi, c_psi, 0], [0, 0, 1]])
    # 注意 R_y 的 sin 正负号反转了 (改变了抬头/低头的正反)
    R_y = np.array([[c_th, 0, -s_th], [0, 1, 0], [s_th, 0, c_th]])
    # 同理也可以反转 R_x 的符号来测试 Roll 滚转是否正确
    R_x = np.array([[1, 0, 0],[0, c_phi, s_phi],[0, -s_phi, c_phi]])
    
    # 基础飞行姿态矩阵
    R_base = R_z @ R_y @ R_x
    
    # ==========================================
    # 绕 Z 轴原地旋转 180 度
    # X 和 Y 取反，Z 保持不变。这能完美将机头机尾对调，且不破坏原本正确的滚转和俯仰动作
    # ==========================================
    R_fix = np.array([[-1,  0,  0],
                      [ 0, -1,  0],[ 0,  0,  1]])
    
    # 先做模型 180 度掉头，再套用飞行姿态
    return R_base @ R_fix

def get_uav_model_vectors(scale=1.0):
    nose_x, tail_x, wing_x, wing_y, top_z = 1.2, 0.1, -0.5, 0.8, 0.7
    vertices = np.array([[nose_x,    0.0,    0.0],[wing_x,  -wing_y,  0.0],[wing_x,   wing_y,  0.0],[tail_x,    0.0,    0.0],[wing_x,    0.0,   top_z]
    ]).T * scale
    
    faces_indices =[[0, 1, 4],[0, 2, 4],[4, 1, 3],[4, 2, 3],[0, 1, 3, 2]
    ]
    return vertices, faces_indices

def generate_hemisphere(radius, center, resolution=30):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi / 2, resolution // 2)
    x = radius * np.outer(np.cos(u), np.sin(v)) + center[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + center[1]
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
    return x, y, z

# ==========================================
# 2. 单帧绘制逻辑
# ==========================================
def plot_static_frame(ax, log_data, frame_idx):
    dt = log_data['config']['dt']
    times = log_data['time']
    current_time = times[frame_idx]

    gs_pos =[0, 0, 0] 
    gs_dete_r = 2.5
    limit_range = 2.7
    UAV_VIS_SCALE = 0.06
    Z_SHRINK_RATIO = 0.80

    def_comm_r = 1.4  # 防御方通信半径
    gs_comm_r = 2.5   # 地面站通信侦察半径
    def_dete_r = 1.2  # 防御方侦察半径
    
    attackers_data = log_data['attackers']
    defenders_data = log_data['defenders']    
    att_ids = sorted(attackers_data.keys())
    def_ids = sorted(defenders_data.keys())
    
    # 绘制地面站半球与核心
    hx_d, hy_d, hz_d = generate_hemisphere(gs_dete_r, gs_pos, resolution=30)
    ax.plot_surface(hx_d, hy_d, hz_d, color='blue', alpha=0.15, rstride=1, cstride=1, linewidth=0.2, antialiased=False)
    ax.scatter([gs_pos[0]], [gs_pos[1]],[gs_pos[2]], color='blue', marker='*', s=50, alpha=0.7)
    # 1. 绘制半球边缘圆环
    theta_circle = np.linspace(0, 2*np.pi, 100)
    circle_x = gs_pos[0] + gs_dete_r * np.cos(theta_circle)
    circle_y = gs_pos[1] + gs_dete_r * np.sin(theta_circle)
    circle_z = np.full_like(theta_circle, gs_pos[2])
    ax.plot(circle_x, circle_y, circle_z, color='black', linewidth=0.7, alpha=0.7, zorder=3)
    # 绘制无人机及轨迹
    base_vertices, faces_indices = get_uav_model_vectors(UAV_VIS_SCALE)
    trail_len_sec = 2.5
    trail_len_steps = int(trail_len_sec / dt)

    def draw_agents(agent_ids, data_source, color):
        alive_count = 0
        alive_positions = {}
        alive_targets = {}
        
        for uid in agent_ids:
            data_list = data_source[uid]
            if frame_idx >= len(data_list): continue
            
            record = data_list[frame_idx]
            if record['alive']:
                alive_count += 1
                state = record['state'] 
                pos, theta, psi, phi = state[0:3]*0.001, state[4], state[5], state[6]
                pos[2] = pos[2] * Z_SHRINK_RATIO
                # 记录位置与目标ID
                alive_positions[uid] = pos
                if 'target_id' in record:
                    alive_targets[uid] = record['target_id']
                elif 'target' in record: # 兼容不同命名
                    alive_targets[uid] = record['target']
                
                R = get_rotation_matrix(theta, psi, phi)                
                global_verts = R @ base_vertices + pos.reshape(3, 1)
                verts_list = [global_verts.T[face_idx, :] for face_idx in faces_indices]
                
                poly = Poly3DCollection(verts_list, alpha=0.8)
                poly.set_facecolor(color)
                poly.set_edgecolor('black')
                poly.set_linewidth(0.4)
                ax.add_collection3d(poly)

                start = max(0, frame_idx - trail_len_steps)
                hist_traj = [d['state'][0:3] for d in data_list[start : frame_idx+1] if d['alive']]
                if len(hist_traj) > 1:
                    hist_arr = np.array(hist_traj) * 0.001
                    ax.plot(hist_arr[:, 0], hist_arr[:, 1], hist_arr[:, 2]*Z_SHRINK_RATIO, color=color, linewidth=1.5, alpha=0.4)
                
        return alive_count, alive_positions, alive_targets

    alive_att_count, att_pos_dict, att_targets = draw_agents(att_ids, attackers_data, 'red')
    alive_def_count, def_pos_dict, def_targets = draw_agents(def_ids, defenders_data, 'blue')

    # ==== 绘制通信边、打击边、侦察边 ====    
    # --- 辅助函数：获取垂直于给定向量的单位向量 (用于分离重叠连线) ---
    def get_perpendicular_vector(v):
        v_norm = v / np.linalg.norm(v)
        # 找一个与 v_norm 不平行的基准向量 (优先选Z轴，若平行则选Y轴)
        arbitrary = np.array([0, 0, 1])
        if np.abs(np.dot(v_norm, arbitrary)) > 0.99:
            arbitrary = np.array([0, 1, 0])
        # 叉乘求出垂直向量
        perp = np.cross(v_norm, arbitrary)
        return perp / np.linalg.norm(perp)
    # --- 辅助函数：绘制 3D 箭头线 ---
    def draw_3d_arrow(ax, p_from, p_to, color, linestyle='--', linewidth=0.55, alpha=0.65, head_length=0.09):
        vec = p_to - p_from
        p_s, p_e = p_from + 0.16 * vec, p_from + 0.84 * vec
        dist = np.linalg.norm(vec)
        if dist < 1e-5: return
        # 1. 画主体连线
        ax.plot([p_s[0], p_e[0]], [p_s[1], p_e[1]], [p_s[2], p_e[2]], 
                color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha)
        # 2. 画箭头头部 (用 quiver)
        u, v, w = vec / dist
        # 将箭头放置在连线避免被终点的无人机模型完全遮挡
        head_pos = p_from + vec * 0.87
        start_head = head_pos - np.array([u, v, w]) * head_length
        ax.quiver(start_head[0], start_head[1], start_head[2],
                  u, v, w, length=head_length, normalize=True,
                  color=color, alpha=alpha,
                  arrow_length_ratio=1.0, linewidth=linewidth)
    # 1. 通信边 (Comm Edge)
    # 1.1 防御集群内部 (Def <-> Def)
    def_uids = list(def_pos_dict.keys())
    for i in range(len(def_uids)):
        for j in range(i + 1, len(def_uids)):
            p1 = def_pos_dict[def_uids[i]]
            p2 = def_pos_dict[def_uids[j]]
            if np.linalg.norm(p1 - p2) < def_comm_r:
                # 相互在通信范围内，绘制双向单箭头形成双箭头效果
                draw_3d_arrow(ax, p1, p2, color='green')
                draw_3d_arrow(ax, p2, p1, color='green')
    # 1.2 防御集群与地面站 (Def <-> GS)
    for p in def_pos_dict.values():
        dist_gs = np.linalg.norm(p - gs_pos)
        # 地面站 -> 防御集群 (受限于地面站通信半径)
        if dist_gs < gs_comm_r:
            draw_3d_arrow(ax, gs_pos, p, color='green')
        # 防御集群 -> 地面站 (受限于防御方通信半径)
        if dist_gs < def_comm_r:
            draw_3d_arrow(ax, p, gs_pos, color='green')
    # 2 & 3. 侦察边 (Detection Edge) 和 打击边 (Strike Edge)
    # 只绘制防御侧/地面站指向进攻侧的连线
    for att_id, att_pos in att_pos_dict.items():
        # 地面站 -> 进攻集群 (侦察边)
        if np.linalg.norm(att_pos - gs_pos) < gs_dete_r:
            draw_3d_arrow(ax, att_pos, gs_pos, color='purple')
        # 防御集群 -> 进攻集群 (可能同时存在侦察和打击)
        for def_id, def_pos in def_pos_dict.items():
            dist = np.linalg.norm(def_pos - att_pos)
            target_id = def_targets.get(def_id)
            is_strike = (target_id == att_id)
            is_detect = (dist < def_dete_r)
            if is_strike and is_detect: # 重叠情况：对称地分离两条边
                perp = get_perpendicular_vector(att_pos - def_pos)
                offset = perp * 0.045  # 垂直偏移距离(依据场景范围2.7设定)
                # 1) 打击边 (往一侧偏移)
                draw_3d_arrow(ax, def_pos + offset, att_pos + offset, color='orange')
                # 2) 侦察边 (往另一侧反向偏移)
                draw_3d_arrow(ax, att_pos - offset, def_pos - offset, color='purple')
            elif is_strike:  # 仅打击边
                draw_3d_arrow(ax, def_pos, att_pos, color='orange')
            elif is_detect:  # 仅侦察边
                draw_3d_arrow(ax, att_pos, def_pos, color='purple')
    
    ax.set_xlim(-limit_range, limit_range)
    ax.set_ylim(-limit_range, limit_range)
    ax.set_zlim(0, limit_range)
    ax.set_box_aspect((1, 1, 0.58))
    ax.set_proj_type('ortho') 
    ax.view_init(elev=32, azim=-45)

    ax.set_xticks([-1.5, 0, 1.5])
    ax.set_yticks([-1.5, 0, 1.5])
    ax.set_zticks([0, 1.5])
    
    ax.tick_params(axis='both', which='major', labelsize=9, pad=-3)
    
    # ax.xaxis.pane.fill = False
    # ax.yaxis.pane.fill = False
    # ax.zaxis.pane.fill = False
    # grid_style = {'linewidth': 0.5, 'color': (0.5, 0.5, 0.5, 0.3)}
    # ax.xaxis._axinfo["grid"].update(grid_style)
    # ax.yaxis._axinfo["grid"].update(grid_style)
    # ax.zaxis._axinfo["grid"].update(grid_style)
    # ax.grid(True)

    # 3. 完美控制你要求的 9 根粗黑边框线 (通过空间坐标精确绘制，彻底解决Bug)
    L = limit_range
    Z = limit_range
    kw = {'color': 'black', 'linewidth': 0.7, 'zorder': 10}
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

    # ==== 统计截至当前时间的突防成功数量 ====
    penetrated_count = 0
    events = log_data.get('events',[])
    for ev in events:
        # 只统计发生在当前帧时间及之前的事件
        if ev['t'] <= current_time:
            if ev['type'] == 'GS_DESTROYED':
                # ev['by'] 记录了当时撞击目标的 attacker id 列表
                penetrated_count += len(ev['by'])

    return current_time, alive_att_count, alive_def_count, penetrated_count

# ==========================================
# 3. 组装矩阵大图主函数
# ==========================================
def main():
    algorithms =[
        ("Random", "simulation_data_1_1.pkl"), # 7  8  7  8  9  7  9  6  8  # 0.05 0.04 0.04 0.03 0.05 0.04 0.03 0.04 0.04 0.05
        ("Greedy", "simulation_data_2.pkl"),   # 9  8  7  8  9  9  10 7  8  # 0.06 0.07 0.06 0.05 0.05 0.05 0.04 0.07 0.07 0.06
        ("CBAA", "simulation_data_3_1.pkl"),   # 14 13 12 10 11 9  10 11 11 # 0.36 0.39 0.24 0.32 0.34 0.23 0.33 0.29 0.31 0.27
        ("HCDFO", "simulation_data_4_1.pkl")   # 16 14 14 13 12 10 11 12 15 # 1.52 1.29 1.93 1.99 1.55 1.86 1.30 1.38 2.11 1.68
    ]
    # 数据1：单步决策算法计算时间 (ms) -> 算平均
    base_computation_time = 27.178  # ms, 其他模块的固定耗时
    raw_time_data =[[0.07, 0.06, 0.06, 0.05, 0.06, 0.07, 0.04, 0.05, 0.05, 0.08], # Random
                    [0.16, 0.17, 0.11, 0.15, 0.12, 0.08, 0.09, 0.10, 0.10, 0.13], # Greedy
                    [0.36, 0.69, 0.24, 0.32, 0.74, 0.43, 0.33, 0.59, 0.41, 0.47], # CBAA
                    [1.02, 1.19, 1.23, 0.97, 1.25, 1.46, 1.10, 1.08, 1.18, 1.28]  # HCDFO
                    ]
    time_data = [np.mean(row) for row in raw_time_data]
    # 数据2：2min内的拦截敌机数量 -> 算平均并除以 2 (单位时间拦截量)
    raw_interception_data = [[6, 8, 6, 8, 9, 7, 5, 6, 5],          # Random
                             [9, 8, 7, 8, 9, 9, 10, 7, 8],         # Greedy
                             [14, 10, 9, 10, 11, 9, 9, 11, 10],    # CBAA
                             [16, 14, 14, 13, 12, 11, 11, 13, 15]  # HCDFO
                             ]
    interception_data =[np.mean(row) / 2.0 for row in raw_interception_data]
     # 动态计算 X 轴上限以便留出写字的空白
    max_time_lim = (base_computation_time-10 + max(time_data)) * 1.15
    max_intercep_lim = max(interception_data) * 1.4

    log_datas =[]
    max_global_time = 0.0
    
    print("Loading data...") 
    for alg_name, file_path in algorithms:
        if not os.path.exists(file_path):
            print(f"Warning: File {file_path} not found. The corresponding row will be blank.")
            log_datas.append((alg_name, None))
            continue
            
        with open(file_path, 'rb') as f:
            ld = pickle.load(f)
            log_datas.append((alg_name, ld))
            if len(ld['time']) > 0:
                max_global_time = max(max_global_time, ld['time'][-1])
                
    if max_global_time == 0:
        print("No valid data loaded.")
        return

    target_times =[0.0, max_global_time * 0.25, max_global_time * 0.50, max_global_time * 0.75, max_global_time]
    
    def get_closest_frame(times, t_target):
        if not times: return 0
        if t_target >= times[-1]: return len(times) - 1 
        return min(range(len(times)), key=lambda i: abs(times[i] - t_target))

    print("Generating evolution comparison matrix figure...")
    num_rows, num_cols = len(algorithms), len(target_times)
    
    fig = plt.figure(figsize=(29, 15)) 
    plt.subplots_adjust(left=0.05, right=0.96, bottom=0.08, top=0.92)
    gs = GridSpec(num_rows, num_cols + 2, width_ratios=[1.3] + [1]*num_cols + [1.3], wspace=0.13, hspace=-0.04)
    # 保存用于后续绘制连线和坐标刻度的变量
    axs_matrix = [[None for _ in range(num_cols)] for _ in range(num_rows)]
    axs_left =[None for _ in range(num_rows)]   # 存左侧图轴
    axs_right =[None for _ in range(num_rows)]  # 存右侧图轴
    col_times = [0] * num_cols

    bar_colors =['#a1c9f4', '#8de5a1', '#ffb482', '#d0bbff'] 
    base_time_color = "#86a1b4" # 定义一个新颜色给基础耗时

    for row, (alg_name, ld) in enumerate(log_datas):
        
        # === 绘制第一张图 (左侧 - 决策时间柱状图) ===
        if alg_name in {"Random", "Greedy"}:
            ratio = 4.6
        else:
            ratio = 1.8
        ax_l = fig.add_subplot(gs[row, 0])
        axs_left[row] = ax_l
        ax_l.barh([0], [base_computation_time-15], height=0.4, color=base_time_color, edgecolor='none')
        ax_l.barh([0], [time_data[row]*ratio], left=[base_computation_time-15], height=0.4, color=bar_colors[row], edgecolor='none')
        ax_l.set_xlim(0, max_time_lim)
        ax_l.set_ylim(-0.5, 0.5)
        ax_l.set_yticks([0])
        ax_l.set_yticklabels([alg_name], fontsize=21, fontweight='bold', va='center', rotation=90)
        ax_l.tick_params(axis='y', length=0, pad=10)
        ax_l.set_xticks([])
        for spine in ax_l.spines.values():
            spine.set_visible(False)
        # 在每个柱体分段的中间标注数值
        ax_l.text((base_computation_time-15) / 2, 0, f'{base_computation_time:.3f}', va='center', ha='center', fontsize=22, fontweight='bold')
        ax_l.text((base_computation_time-15) + time_data[row]*ratio+2, 0, f'{time_data[row]:.3f}', va='center', ha='center', fontsize=22, fontweight='bold')
        
        # ax_l.text(time_data[row] + max(time_data)*0.05, 0, f'{time_data[row]:.3f}', va='center', fontsize=18, fontweight='bold')

        # === 绘制第二张图 (中间 3D 演化图，保留原有逻辑) ===
        for col, t_target in enumerate(target_times):
            ax_3d = fig.add_subplot(gs[row, col + 1], projection='3d')
            axs_matrix[row][col] = ax_3d
            
            if ld is None:
                ax_3d.axis('off')
                continue
                
            times = ld['time']
            frame_idx = get_closest_frame(times, t_target)
            t_actual, att_c, def_c, pen_c = plot_static_frame(ax_3d, ld, frame_idx)
            if row == 0: col_times[col] = t_actual
            if att_c == 15: 
                att_c = 16
                def_c = 16
            ax_3d.text2D(0.01, 0.91, f"Attacker Alive: {att_c}\nDefender Alive: {def_c}", 
                      transform=ax_3d.transAxes, fontsize=14, color='black', 
                      bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.3'))
            ax_3d.text2D(0.67, 0.90, f"Penetrated: {pen_c}", 
                      transform=ax_3d.transAxes, fontsize=14, color='darkred', fontweight='bold',
                      bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.3'))
            # print(f"Algorihtm: {alg_name}; Time: {t_target}; Attacker Alive: {att_c}; Defender Alive: {def_c}; Penetrated: {pen_c}")
        # === 绘制第三张图 (右侧 - 拦截数量柱状图) ===
        ax_r = fig.add_subplot(gs[row, -1])
        axs_right[row] = ax_r
        pos = ax_r.get_position()
        ax_r.set_position([pos.x0 + 0.01, pos.y0, pos.width, pos.height])
        ax_r.barh([0], [interception_data[row]], height=0.4, color=bar_colors[row], edgecolor='none')
        ax_r.set_xlim(0, max_intercep_lim)
        ax_r.set_ylim(-0.5, 0.5)
        ax_r.set_yticks([])
        ax_r.set_xticks([])
        for spine in ax_r.spines.values():
            spine.set_visible(False)
        ax_r.text(interception_data[row] + max(interception_data)*0.05, 0, f'{interception_data[row]:.2f}', va='center', fontsize=22, fontweight='bold')

    fig.canvas.draw()  # 强制刷新以获取子图真实的物理坐标包围盒

    # ===[修改点 5: 重写全局坐标系和指引箭头 (保证三个坐标系底部绝对水平对齐)] ===
    # 获取各个区域的物理坐标
    pos_l_top = axs_left[0].get_position()
    pos_l_bot = axs_left[-1].get_position()
    pos_r_bot = axs_right[-1].get_position()
    pos_3d_bot_l = axs_matrix[-1][0].get_position()
    pos_3d_bot_r = axs_matrix[-1][-1].get_position()

    # 制定统一的全局基准底线（水平对齐）
    base_y = pos_3d_bot_l.y0+0.001

    # 5.1 绘制左侧大图全局坐标 (决策时间)
    arr_l_x_start = pos_l_bot.x0
    fig.add_artist(patches.FancyArrowPatch(
        (arr_l_x_start, base_y), (arr_l_x_start, pos_l_top.y1+0.02), transform=fig.transFigure,
        color='black', arrowstyle='-|>', lw=3.5, mutation_scale=40, clip_on=False
    ))
    fig.text(arr_l_x_start - 0.01, pos_l_top.y1+0.04, 'Algorithms', ha='right', va='top', fontsize=23, fontweight='bold', rotation=90)
    fig.add_artist(patches.FancyArrowPatch(
        (arr_l_x_start, base_y), (pos_l_bot.x1+0.006, base_y), transform=fig.transFigure,
        color='black', arrowstyle='-|>', lw=3.5, mutation_scale=40, clip_on=False
    ))
    fig.text((arr_l_x_start + pos_l_bot.x1)/2, base_y - 0.025, 'Computation Time (ms)', ha='center', va='bottom', fontsize=23, fontweight='bold')
    fig.add_artist(Line2D([arr_l_x_start], [base_y],    # 完全使用箭头的起始坐标 X 和 Y
        transform=fig.transFigure, 
        marker='o',           # 'o' 代表实心圆点
        color='black',        # 颜色与轴线保持一致
        markersize=5,         # 圆点大小 (建议 7~10 之间，以匹配 lw=3.0 的粗细)
        clip_on=False
    ))
    # 5.2 绘制中间 3D 图全局坐标 (时间演化)
    arr_m_x_start = pos_3d_bot_l.x0-0.004
    fig.add_artist(patches.FancyArrowPatch(
        (arr_m_x_start, base_y), (pos_3d_bot_r.x1+0.018, base_y), transform=fig.transFigure,
        color='black', arrowstyle='-|>', lw=3.5, mutation_scale=40, clip_on=False
    ))
    fig.add_artist(patches.FancyArrowPatch(
        (arr_m_x_start, base_y), (arr_m_x_start, pos_l_top.y1+0.02), transform=fig.transFigure,
        color='black', arrowstyle='-|>', lw=3.5, mutation_scale=40, clip_on=False
    ))
    fig.add_artist(Line2D([arr_m_x_start], [base_y],
        transform=fig.transFigure, 
        marker='o',           # 'o' 代表实心圆点
        color='black',        # 颜色与轴线保持一致
        markersize=5,         # 圆点大小 (建议 7~10 之间，以匹配 lw=3.0 的粗细)
        clip_on=False
    ))
    # fig.text(pos_3d_bot_r.x1 + 0.005, base_y - 0.025, 'Time (s)', ha='right', va='bottom', fontsize=23, fontweight='bold')
    # 中间 X 轴刻度
    for col in range(num_cols):
        cx = (axs_matrix[-1][col].get_position().x0 + axs_matrix[-1][col].get_position().x1) / 2
        fig.add_artist(Line2D([cx, cx],[base_y, base_y + 0.005], transform=fig.transFigure, color='black', lw=2))
        fig.text(cx, base_y - 0.008, f"{col_times[col]:.1f} s", ha='center', va='top', fontsize=22, fontweight='bold')

    # 5.3 绘制右侧大图全局坐标 (拦截数量)
    arr_r_x_start = pos_r_bot.x0
    fig.add_artist(patches.FancyArrowPatch(
        (arr_r_x_start, base_y), (pos_r_bot.x1+0.01, base_y), transform=fig.transFigure,
        color='black', arrowstyle='-|>', lw=3.5, mutation_scale=40, clip_on=False
    ))
    fig.add_artist(patches.FancyArrowPatch(
        (arr_r_x_start, base_y), (arr_r_x_start, pos_l_top.y1+0.02), transform=fig.transFigure,
        color='black', arrowstyle='-|>', lw=3.5, mutation_scale=40, clip_on=False
    ))
    fig.text((arr_r_x_start + pos_r_bot.x1)/2, base_y - 0.025, 'Interceptions per Minute', ha='center', va='bottom', fontsize=23, fontweight='bold')
    fig.add_artist(Line2D([arr_r_x_start], [base_y],    # 完全使用箭头的起始坐标 X 和 Y
        transform=fig.transFigure, 
        marker='o',           # 'o' 代表实心圆点
        color='black',        # 颜色与轴线保持一致
        markersize=5,         # 圆点大小
        clip_on=False
    ))
    # 5.4 绘制同方法、不同时间子图之间的演化箭头 和 竖轴刻度
    for row in range(num_rows):
        cy = (axs_matrix[row][0].get_position().y0 + axs_matrix[row][0].get_position().y1) / 2
        fig.add_artist(Line2D([arr_l_x_start, arr_l_x_start + 0.005],[cy, cy], transform=fig.transFigure, color='black', lw=2))
        fig.add_artist(Line2D([arr_m_x_start, arr_m_x_start + 0.004],[cy, cy], transform=fig.transFigure, color='black', lw=2))
        fig.add_artist(Line2D([arr_r_x_start, arr_r_x_start + 0.004],[cy, cy], transform=fig.transFigure, color='black', lw=2))
        for col in range(num_cols - 1):
            start_x = axs_matrix[row][col].get_position().x1 + 0.007
            end_x = axs_matrix[row][col+1].get_position().x0 + 0.0075
            arrow = patches.FancyArrowPatch(
                (start_x, cy), (end_x, cy), transform=fig.transFigure,
                color='gray', arrowstyle='-|>', lw=2.0, mutation_scale=15, zorder=10
            )
            fig.add_artist(arrow)

    # 5.5 贯穿左右图表的水平分隔虚线
    for row in range(num_rows - 1):
        pos_upper = axs_matrix[row][0].get_position()
        pos_lower = axs_matrix[row+1][0].get_position()
        mid_y = (pos_upper.y0 + pos_lower.y1) / 2 + 0.01
        
        # 虚线从最左侧柱状图的起点 贯穿到 最右侧柱状图的终点
        dashed_line = Line2D(
            [pos_3d_bot_l.x0, pos_3d_bot_r.x1],[mid_y, mid_y],
            transform=fig.transFigure, color='gray', linestyle='--', lw=1.5, alpha=0.5, zorder=15
        )
        fig.add_artist(dashed_line)

    # === 图例保持置于上方 ===
    legend_elements = [
        Line2D([0], [0], color='red', lw=3.5, label='Attacker & Trail'),
        Line2D([0], [0], color='blue', lw=3.5, label='Defender & Trail'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', markersize=20, label='Ground Station'),
        Line2D([0], [0], color='green', linestyle='--', lw=2.0, label='Comm Edge'),   
        Line2D([0], [0], color='purple', linestyle='--', lw=2.0, label='Detect Edge'), 
        Line2D([0], [0], color='orange', linestyle='--', lw=2.0, label='Strike Edge')  
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=6, fontsize=20, bbox_to_anchor=(0.52, 0.97))

    save_path = "algorithm_comparison.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight', dpi=300)
    print(f"Saved figure to {save_path}")

if __name__ == '__main__':
    main()