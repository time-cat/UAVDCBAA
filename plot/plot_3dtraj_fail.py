import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.signal import savgol_filter
from mpl_toolkits.mplot3d.proj3d import proj_transform
from matplotlib.text import Annotation

# ==========================================
# 1. 3D 空间自适应标注辅助类与函数
# ==========================================
class Annotation3D(Annotation):
    """自适应 3D 空间投影的单箭头标注类"""
    def __init__(self, text, xyz, *args, **kwargs):
        super().__init__(text, xy=(0, 0), *args, **kwargs)
        self._xyz = xyz

    def draw(self, renderer):
        x2, y2, _ = proj_transform(*self._xyz, self.axes.get_proj())
        self.xy = (x2, y2)
        super().draw(renderer)

def annotate3D(ax, text, xyz, *args, **kwargs):
    annotation = Annotation3D(text, xyz, *args, **kwargs)
    ax.add_artist(annotation)
    return annotation

# ==========================================
# 2. 学术论文排版风格配置 (Times New Roman & STIX)
# ==========================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'] + plt.rcParams['font.serif'],
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': True,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.labelsize': 14,
    'ytick.labelsize': 14
})

# ==========================================
# 3. 通用辅助函数（数据平滑与样式配置）
# ==========================================
def smooth_signal(data, window_len=51, polyorder=2):
    """通用平滑辅助函数，通过 Savitzky-Golay 滤波器处理数据"""
    n = len(data)
    if n <= polyorder + 2:
        return data
    wl = window_len
    if wl >= n:
        wl = n if n % 2 == 1 else n - 1
    if wl <= polyorder:
        return data
    return savgol_filter(data, wl, polyorder)

def style_3d_axes(ax):
    """应用学术风格至 3D 坐标轴（包含主轴线加粗、刻度朝内等）"""
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor('none')  
        axis.line.set_color('black')  
        axis.line.set_linewidth(2.0)  
        axis._axinfo['tick']['inward_factor'] = 0.0
        axis._axinfo['tick']['outward_factor'] = 0.5
        axis._axinfo['tick']['linewidth'][True] = 2.0

    ax.tick_params(axis='x', which='major', pad=-4)
    ax.tick_params(axis='y', which='major', pad=-4)
    ax.tick_params(axis='z', which='major', pad=-4) 
    
    grid_style = {'linewidth': 0.5, 'color': (0.7, 0.7, 0.7, 0.6), 'linestyle': '--'}
    ax.xaxis._axinfo["grid"].update(grid_style)
    ax.yaxis._axinfo["grid"].update(grid_style)
    ax.zaxis._axinfo["grid"].update(grid_style)

def style_2d_axes(ax):
    """应用半框学术风格至 2D 坐标轴，并开启网格"""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2.0)
    ax.spines['bottom'].set_linewidth(2.0)
    ax.tick_params(width=2.0, length=5)
    ax.grid(True, linestyle=':', alpha=0.5)

def add_interception_line(ax, t_int):
    """在 X 轴上添加垂直拦截时间虚线，并将其完美融入刻度中"""
    if t_int is None:
        return
    ax.axvline(x=t_int, color='dimgray', linestyle='--', linewidth=1.5, alpha=0.8, zorder=1)
    ax.set_xticks([0, 30, 60, 90, 120, t_int])
    ax.set_xticklabels(['0', '30', '60', '90', '120', f'${t_int:.1f}\\,$'])

# ==========================================
# 4. 单智能体数据提取与平滑
# ==========================================
def process_agent_data(agent_log, times):
    """提取单个智能体的数据并应用平滑滤波器"""
    alive_indices = [i for i, record in enumerate(agent_log) if record['alive']]
    if not alive_indices:
        return None
        
    raw_pos = np.array([agent_log[i]['state'][0:3] for i in alive_indices])
    
    # 轨迹位置三维分别平滑
    smoothed_pos = np.column_stack([
        smooth_signal(raw_pos[:, dim], window_len=61) for dim in range(3)
    ])

    # if len(smoothed_pos) > 0:
    #     smoothed_pos[0] = raw_pos[0]   # 强制起点对齐，防止滤波器溢出导致漂移
    #     # smoothed_pos[-1] = raw_pos[-1] # 强制终点对齐
        
    # 精确截断至死亡发生的瞬间
    end_idx = alive_indices[-1] + 1
    states = np.array([step['state'] for step in agent_log[:end_idx]])
    
    if end_idx > len(smoothed_pos):
        smoothed_pos = np.vstack([smoothed_pos, agent_log[end_idx-1]['state'][0:3]])
        
    # 提取并平滑速度与姿态角
    raw_vel = states[:, 3]
    raw_pitch = np.rad2deg(states[:, 4])
    
    # 偏航角 Yaw 展开及无缝平滑
    raw_yaw_unwrapped = np.rad2deg(np.unwrap(states[:, 5])) 
    smoothed_yaw_unwrapped = smooth_signal(raw_yaw_unwrapped, window_len=101)
    final_yaw = (smoothed_yaw_unwrapped + 180) % 360 - 180
    
    return {
        'times': times[:end_idx],
        'pos': smoothed_pos * 0.001,                     # 单位换算为 km
        'vel': smooth_signal(raw_vel, window_len=81),     # 平滑速度
        'pitch': smooth_signal(raw_pitch, window_len=81), # 平滑俯仰角
        'yaw': final_yaw,
        'end_idx': end_idx
    }

def truncate_agent_data(agent_data, cutoff_time):
    """将智能体的数据截断至锁定的截止时间"""
    if agent_data is None:
        return None
    
    # 筛选出小于等于截止时间的数据索引
    mask = agent_data['times'] <= cutoff_time
    
    return {
        'times': agent_data['times'][mask],
        'pos': agent_data['pos'][mask],
        'vel': agent_data['vel'][mask],
        'pitch': agent_data['pitch'][mask],
        'yaw': agent_data['yaw'][mask],
        'end_idx': np.sum(mask) # 更新有效数据长度
    }

# ==========================================
# 5. 主程序入口
# ==========================================
def main():
    filename = "simulation_data_fail.pkl"
    print(f"Loading data from {filename}...")
    try:
        with open(filename, 'rb') as f:
            log_data = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: {filename} not found.")
        return

    times = np.array(log_data['time'])
    att_id = list(log_data['attackers'].keys())[0]
    def_id = list(log_data['defenders'].keys())[0]
    
    att_data = process_agent_data(log_data['attackers'][att_id], times)
    def_data = process_agent_data(log_data['defenders'][def_id], times)
    # 确定锁定的截止时间 (例如：拦截时间或摧毁时间)
    cutoff_time = None
    for event in log_data.get('events', []):
        # 如果是失败场景，锁定 TARGET_DESTROYED 时间
        if event['type'] == 'TARGET_DESTROYED':
            cutoff_time = event['t']
            break
        # 如果是成功场景，锁定 INTERCEPTION 时间
        elif event['type'] == 'INTERCEPTION':
            cutoff_time = event['t']
            break
    # 如果日志中没有事件，默认取进攻方结束时间
    if cutoff_time is None:
        cutoff_time = att_data['times'][-1]
    # 执行截断：此时 att_data 和 def_data 的时间长度将完全一致，均止于 cutoff_time
    att_data = truncate_agent_data(att_data, cutoff_time)
    def_data = truncate_agent_data(def_data, cutoff_time)
        
    target_pos = np.array(log_data['metadata'][att_id]['target_pos']) * 0.001  # km
    gs_pos = np.array([0, 0, 0])                                               # km
    c_att, c_def = 'red', 'blue'
    interception_time = 146.5

    # 创建扁平大画布
    fig = plt.figure(figsize=(15, 7.0))

    # ------------------------------------------
    # Subplot 1: 3D 轨迹图
    # ------------------------------------------
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    style_3d_axes(ax1)
        
    line_att, = ax1.plot(att_data['pos'][:, 0], att_data['pos'][:, 1], att_data['pos'][:, 2], 
                         color=c_att, linewidth=2.5, label='Intruder', clip_on=False)
    line_def, = ax1.plot(def_data['pos'][:, 0], def_data['pos'][:, 1], def_data['pos'][:, 2], 
                         color=c_def, linewidth=2.5, label='Defender', clip_on=False)
    
    start_pt = ax1.scatter(*att_data['pos'][0], color='black', marker='s', s=20, clip_on=False)
    ax1.scatter(*def_data['pos'][0], color='black', marker='s', s=20, clip_on=False)
    
    # 将进攻者起始点投影到三个坐标面上 (z=0, x=-1, y=-1)
    x, y, z = att_data['pos'][0]
    # 投影到底部 XY 面 (z = 0)
    ax1.plot([x, x], [y, y], [z, 0], color=c_att, linestyle='--', linewidth=1.5, clip_on=False)
    ax1.scatter(x, y, 0, color='black', marker='o', s=10, clip_on=False)
    # 投影到左侧面 YZ 面 (x = -1)
    ax1.plot([x, -1], [y, y], [z, z], color=c_att, linestyle='--', linewidth=1.5, clip_on=False)
    ax1.scatter(-1, y, z, color='black', marker='o', s=10, clip_on=False)
    # 投影到后侧面 XZ 面 (y = -1)
    ax1.plot([x, x], [y, -1], [z, z], color=c_att, linestyle='--', linewidth=1.5, clip_on=False)
    ax1.scatter(x, -1, z, color='black', marker='o', s=10, clip_on=False)
    
    gs_pt = ax1.scatter(*gs_pos, color='black', marker='*', s=60, label='Ground Station', clip_on=False)
    
    # 提取特定时刻的 3D 位置点并进行标注
    t_mid = 70.0
    att_pos_mid = np.array([np.interp(t_mid, att_data['times'], att_data['pos'][:, i]) for i in range(3)])
    def_pos_mid = np.array([np.interp(t_mid, def_data['times'], def_data['pos'][:, i]) for i in range(3)])
    
    int_p = np.array([np.interp(interception_time, att_data['times'], att_data['pos'][:, i]) for i in range(3)])
    
    ax1.scatter(*att_pos_mid, color='black', marker='o', s=30, clip_on=False)
    ax1.scatter(*def_pos_mid, color='black', marker='o', s=30, clip_on=False)
    int_pt = ax1.scatter(*int_p, color='black', marker='o', s=30, label='Trajectory Point', clip_on=False)

    # 3D 文本标注
    annotate3D(ax1, '$t = 0.0\\,\\mathrm{s}$', xyz=def_data['pos'][0], xytext=(10, -15), textcoords='offset points', fontsize=12, fontweight='bold', ha='center', va='center')
    annotate3D(ax1, '$t = 0.0\\,\\mathrm{s}$', xyz=att_data['pos'][0], xytext=(-20, -10), textcoords='offset points', fontsize=12, fontweight='bold', ha='center', va='center')
    annotate3D(ax1, '$t = 70.0\\,\\mathrm{s}$', xyz=att_pos_mid, xytext=(-15, 10), textcoords='offset points', fontsize=12, fontweight='bold', ha='center', va='center')
    annotate3D(ax1, '$t = 146.5\\,\\mathrm{s}$', xyz=int_p, xytext=(10, 15), textcoords='offset points', fontsize=12, fontweight='bold', ha='center', va='center')

    # 图例构建（使用占位 Rectangle 保持双列排版对齐）
    empty_patch = mpatches.Rectangle((0, 0), 1, 1, fill=False, edgecolor='none', visible=False)
    handles = [
        line_att, line_def, empty_patch,
        gs_pt, int_pt if int_pt is not None else empty_patch, start_pt
    ]
    labels = [
        'Intruder', 'Defender', '',
        'Ground Station', 'Trajectory Point' if int_pt is not None else '', 'Starting Point'
    ]
    ax1.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.45, 1.02), fontsize=10, 
               frameon=False, ncol=2, columnspacing=1.0, handletextpad=0.8)
    
    ax1.set_xlim(-1, 7)
    ax1.set_ylim(-1, 7)
    ax1.set_zlim(0, 6)
    ax1.set_xticks([-1, 1, 3, 5, 7])
    ax1.set_yticks([-1, 1, 3, 5, 7])
    ax1.set_title('(a) 3D Trajectories', fontsize=14, fontweight='bold')
    ax1.set_xlabel('X (km)', fontsize=13, labelpad=-11)
    ax1.set_ylabel('Y (km)', fontsize=13, labelpad=-9)
    ax1.zaxis.set_rotate_label(False)
    ax1.set_zlabel('Z (km)', fontsize=13, labelpad=-14.2, rotation=90)
    ax1.set_box_aspect((1, 1, 0.45), zoom=1.65)
    ax1.view_init(elev=30, azim=20)
    
    # ------------------------------------------
    # Subplot 2: 俯仰角曲线
    # ------------------------------------------
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(att_data['times'], att_data['pitch'], color=c_att, linewidth=2.5, label='Intruder')
    ax2.plot(def_data['times'], def_data['pitch'], color=c_def, linewidth=2.5, label='Defender')
    add_interception_line(ax2, interception_time) 
    
    pitch_val = np.interp(interception_time, att_data['times'], att_data['pitch'])
    ax2.scatter(interception_time, pitch_val, color='black', marker='o', s=40, zorder=5, clip_on=False)
    ax2.annotate('Target Destroyed', xy=(interception_time-1.2, pitch_val+5), xytext=(interception_time - 60, pitch_val + 25),
                 arrowprops=dict(arrowstyle="->", color="black", lw=2.0), fontsize=12)
    ax2.set_ylim(-45, 75)
    ax2.set_yticks([-45, -15, 15, 45, 75])
    ax2.set_title('(b) Pitch Angle Over Time', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time $t$ (s)', fontsize=14)
    ax2.set_ylabel(r'Pitch $\theta$', fontsize=14)
    ax2.legend(loc='upper left', fontsize=10, frameon=False)

    # ------------------------------------------
    # Subplot 3: 偏航角曲线
    # ------------------------------------------
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(att_data['times'], att_data['yaw'], color=c_att, linewidth=2.5, label='Intruder')
    ax3.plot(def_data['times'], def_data['yaw'], color=c_def, linewidth=2.5, label='Defender')
    add_interception_line(ax3, interception_time) 
    
    yaw_val = np.interp(interception_time, att_data['times'], att_data['yaw'])
    ax3.scatter(interception_time, yaw_val, color='black', marker='o', s=40, zorder=5, clip_on=False)
    ax3.annotate('Target Destroyed', xy=(interception_time-1.2, yaw_val+10.0), xytext=(interception_time - 50, yaw_val + 80),
                 arrowprops=dict(arrowstyle="->", color="black", lw=2.0), fontsize=12)
    ax3.set_ylim(-180, 180)
    ax3.set_yticks([-180, -90, 0, 90, 180])
    ax3.set_title('(c) Yaw Angle Over Time', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time $t$ (s)', fontsize=14)
    ax3.set_ylabel(r'Yaw $\psi$', fontsize=14)
    ax3.legend(loc='upper right', fontsize=10, frameon=False)

    # ------------------------------------------
    # Subplot 4: 速度剖面曲线
    # ------------------------------------------
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(att_data['times'], att_data['vel'], color=c_att, linewidth=2.5, label='Intruder')
    ax4.plot(def_data['times'], def_data['vel'], color=c_def, linewidth=2.5, label='Defender')
    add_interception_line(ax4, interception_time) 
    
    vel_val = np.interp(interception_time, att_data['times'], att_data['vel'])
    ax4.scatter(interception_time, vel_val, color='black', marker='o', s=40, zorder=5, clip_on=False)
    ax4.annotate('Target Destroyed', xy=(interception_time-2, vel_val-2), 
                 xytext=(interception_time - 65, vel_val - 30),
                 arrowprops=dict(arrowstyle="->", color="black", lw=2.0), fontsize=12)
    ax4.set_ylim(20, 120)
    ax4.set_yticks([20, 40, 60, 80, 100, 120])
    ax4.set_title('(d) Velocity Profiles', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time $t$ (s)', fontsize=14)
    ax4.set_ylabel('Velocity $v$ (m/s)', fontsize=14)
    ax4.legend(loc='upper right', fontsize=10, frameon=False)

        # ------------------------------------------
    # Subplot 5: 攻防相距曲线
    # ------------------------------------------
    ax5 = fig.add_subplot(2, 3, 5)
    min_len = min(att_data['end_idx'], def_data['end_idx'])
    t_common = times[:min_len]
    dist_ad = np.linalg.norm(att_data['pos'][:min_len] - def_data['pos'][:min_len], axis=1)
    dist_ad_smooth = smooth_signal(dist_ad, window_len=11)
    
    # 主图绘制，使用统一线宽
    ax5.plot(t_common, dist_ad_smooth, color='black', linewidth=2.0)
    add_interception_line(ax5, interception_time) 
    ax5.axhline(y=3.0, color='green', linestyle='--', linewidth=2.0)
    ax5.text(40, 3.3, 'Detection Limit (3.0 km)', fontsize=13)
    
    ax5.set_ylim(0, 8)
    ax5.set_yticks([0, 2, 4, 6, 8])
    ax5.set_title('(e) Inter-UAV Distance', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Time $t$ (s)', fontsize=14)
    ax5.set_ylabel('Distance $d_{ad}$ (km)', fontsize=14)
    
    # 局部放大图 (Inset Plot) 
    axins = ax5.inset_axes([0.45, 0.61, 0.45, 0.33])
    # 放大图绘制，使用统一线宽
    axins.plot(t_common, dist_ad_smooth, color='black', linewidth=2.0)
    
    # 设置局部放大的时间窗口
    t_zoom_min, t_zoom_max = 135.0, 146.7
    axins.set_xlim(t_zoom_min, t_zoom_max)
    axins.set_ylim(0.15, 0.38)
    # 细节微调（刻度朝内，边框变细，开启网格）
    axins.tick_params(axis='both', which='major', direction='in', labelsize=11, width=1.0, length=3)
    axins.grid(True, linestyle='--', alpha=0.6)
    for spine in axins.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color('black')
    # 计算 146.5s 处的精确相距距离
    dist_val_at_int = np.interp(interception_time, t_common, dist_ad_smooth)
    # 在放大图中用红点标出
    axins.scatter(interception_time, dist_val_at_int, color='red', marker='o', s=25, zorder=5)
    axins.axhline(y=dist_val_at_int, color='red', linestyle='--', linewidth=1.2)
    dist_m = dist_val_at_int * 1000.0
    axins.text(t_zoom_min + 3.0, dist_val_at_int + 0.02, f"{dist_m:.1f} m", fontsize=11)

    # ------------------------------------------
    # Subplot 6: 进攻者到目标点的距离曲线
    # ------------------------------------------
    ax6 = fig.add_subplot(2, 3, 6)
    dist_at = np.linalg.norm(att_data['pos'] - target_pos, axis=1)
    dist_at_smooth = smooth_signal(dist_at, window_len=11)
    
    ax6.plot(att_data['times'], dist_at_smooth, color='black', linewidth=2.5)
    add_interception_line(ax6, interception_time) 
    
    dist_val = np.interp(interception_time, t_common, dist_at_smooth)
    ax6.scatter(interception_time, dist_val, color='black', marker='o', s=40, zorder=5, clip_on=False)
    ax6.annotate('Target Destroyed', xy=(interception_time-1.0, dist_val+0.4), xytext=(interception_time - 60, dist_val + 5.5), 
                 arrowprops=dict(arrowstyle="->", color="black", lw=2.0), fontsize=12)
    ax6.set_ylim(0, 10)
    ax6.set_yticks([0, 2, 4, 6, 8, 10])
    ax6.set_title('(f) Distance to Target', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Time $t$ (s)', fontsize=14)
    ax6.set_ylabel('Distance $d_{at}$ (km)', fontsize=14)

    # 统一设置所有 2D 子图的学术半框和网格格式
    for ax in [ax2, ax3, ax4, ax5, ax6]:
        style_2d_axes(ax)

    # 间距调整与保存
    plt.tight_layout()
    fig.subplots_adjust(wspace=0.28, hspace=0.32)
    
    save_path = "3d_traj_fail.pdf"
    plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Academic figure successfully generated and saved to: {save_path}")
    plt.close()

if __name__ == "__main__":
    main()