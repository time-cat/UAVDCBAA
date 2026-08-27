import matplotlib.pyplot as plt
import numpy as np
import matplotlib.lines as mlines
from matplotlib.patches import Rectangle
from matplotlib.patches import FancyArrowPatch

# 设置全局字体 (适应IEEE Trans风格, 纯正的数学感)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif":["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10,
})

colors = ['#2ca02c', '#d95f02', '#7b1fa2', '#8c564b']

# ================= 数据准备 =================
B_val = np.array([[2.44, 4.15, 1.25],[1.97, 0.91, 2.36],[2.47, 0.72, 2.84],[2.96, 0.70, 3.75]])
C_val = np.array([[0.65, 0.75, 1.92],[0.77, 0.59, 0.90],[1.30, 1.29, 2.01]])
H_val = np.array([[0.8, 0.2, 0.9],[0.4, 0.3, 0.5],[0.7, 0.6, 0.9],[0.5, 0.6, 0.8]])
enemy_coords = np.array([
    [2.94128812, 1.56338295],
    [1.90966003, 2.29427084],
    [2.29486588, 1.25305674]
])
def calculate_dist_matrix(coords):
    n = len(coords)
    D = np.zeros((n, n))
    for j in range(n):
        for k in range(n):
            # 计算欧氏距离
            D[j, k] = np.linalg.norm(coords[j] - coords[k])
    return D
D_val = calculate_dist_matrix(enemy_coords)

def draw_bifurcated_arrow(ax, start_pos, mid_pos, end_pos1, end_pos2, heavy_arrow_props, lw_main=4.5, lw_branch=1.5):
    """绘制一个分叉箭头：从start到mid是粗线，从mid到两个end是细箭头"""
    # 绘制主干 (粗线)
    trunk = FancyArrowPatch(start_pos, mid_pos-np.array([0.01,0.01]), connectionstyle="arc3,rad=0.1", 
                            arrowstyle='-', color='black', linewidth=lw_main, alpha=1.0, zorder=7)
    ax.add_patch(trunk)
    
    # 绘制分支1 (带箭头)
    ax.annotate("", xy=end_pos1, xytext=mid_pos,
                arrowprops=dict(**heavy_arrow_props, connectionstyle="arc3,rad=0.2"), zorder=7)
    # 绘制分支2 (带箭头)
    ax.annotate("", xy=end_pos2, xytext=mid_pos,
                arrowprops=dict(**heavy_arrow_props, connectionstyle="arc3,rad=0.3"), zorder=7)
    
def draw_nodes(ax, pos_d, pos_a1, pos_a2, d_colors):
    """绘制所有节点，内部带有文字标签"""
    # 1. 绘制第一组节点 (D1, D2, D3, D4)
    for i, (x, y) in enumerate(pos_d):
        ax.scatter(x, y, s=720, c=d_colors[i], marker='s', edgecolors='black', linewidths=1.8, zorder=5)
        ax.text(x, y, f'D{i}', color='white', fontsize=12, 
                 ha='center', va='center', zorder=6)
    # 2. 绘制第二组节点 (A1, A2, A3)
    for i, (x, y) in enumerate(pos_a1):
        ax.scatter(x, y, s=800, c='#d62728', marker='o', edgecolors='black', linewidths=1.5, zorder=5)
        ax.text(x, y, f'A{i}', color='white', fontsize=12, 
                 ha='center', va='center', zorder=6)
    # 3. 绘制第三组节点 (A1, A2, A3)
    for i, (x, y) in enumerate(pos_a2):
        ax.scatter(x, y, s=800, c='#d62728', marker='o', edgecolors='black', linewidths=1.5, zorder=5)
        ax.text(x, y, f'A{i}', color='white', fontsize=12, 
                 ha='center', va='center', zorder=6)
        
    ax.axis('off')


def draw_stage_boxes(ax, width, is_top=True):
    """
    在子图中绘制表示阶段的虚线背景框
    width: 节点列之间的间距
    is_top: 是否为第一行（决定文字标注的位置）
    """
    x_start = 0.0
    x_mid   = width
    x_end   = 2 * width
    y_min   = 0.0
    y_max   = 3.8
    line_style = {'color': 'gray', 'linestyle': '--', 'linewidth': 1.2, 'zorder': 1, 'alpha': 0.6}
    ax.plot([x_start, x_start], [y_min, y_max], **line_style) # 最左侧竖线
    ax.plot([x_mid, x_mid], [y_min, y_max], **line_style)     # 中间分割竖线
    ax.plot([x_end, x_end], [y_min, y_max], **line_style)     # 最右侧竖线

    if is_top:
        # 只在第一行顶部添加标题
        ax.text(width/2, 3.75, 'Stage I: Assignment', ha='center', va='bottom', 
                fontsize=12, fontweight='bold', color='#333333')
        ax.text(width*1.5, 3.75, 'Stage II: Transition', ha='center', va='bottom', 
                fontsize=12, fontweight='bold', color='#333333')

def plot_model_formulation(ax_net, ax_side, pos_d, pos_a1, pos_a2, width):
    """图1: 绘制第一行 (左侧网络 + 右侧图例)"""
    draw_stage_boxes(ax_net, width, is_top=True)
    draw_nodes(ax_net, pos_d, pos_a1, pos_a2, d_colors=['#1f77b4', '#1f77b4', '#1f77b4', '#1f77b4'])

    v_b_min, v_b_max = np.min(B_val) - 0.7, np.max(B_val)
    v_c_min, v_c_max = np.min(C_val) - 0.3, np.max(C_val)
    h_min, h_max = np.min(H_val), np.max(H_val)
    d_min, d_max = np.min(D_val), np.max(D_val)
    cmap_b = plt.cm.Blues
    cmap_c = plt.cm.Reds
    norm_b = plt.Normalize(vmin=v_b_min, vmax=v_b_max)
    norm_c = plt.Normalize(vmin=v_c_min, vmax=v_c_max)
    
    textposx_da1 = [
        [0.55, 0.57, 0.20],
        [0.29, 0.45, 0.44],
        [0.28, 0.48, 0.44],
        [0.23, 0.48, 0.40]
    ]
    textposy_da1 = [
        [3.35, 2.99, 2.85],
        [2.58, 2.36, 2.11],
        [1.88, 1.67, 1.38],
        [1.00, 0.73, 0.35]
    ]
    # 1. 绘制左侧网络连线
    for i, p1 in enumerate(pos_d):
        for j, p2 in enumerate(pos_a1):
            cost = B_val[i, j]
            h = H_val[i, j]
            color = cmap_b(norm_b(cost))
            lw = 0.2 + h * 5.6
            ax_net.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, alpha=0.85, linestyle='-', linewidth=lw, zorder=2)
            
            ax_net.text(textposx_da1[i][j], textposy_da1[i][j], f'$b_{{{i}{j}}}$', color='black', 
                    fontsize=11, ha='center', va='bottom', zorder=4)
    textposx_a1a2 = [
        [1.90, 2.00, 1.70],
        [1.75, 1.90, 1.80],
        [1.68, 1.95, 1.89],
    ]
    textposy_a1a2 = [
        [3.03, 2.72, 2.47],
        [2.23, 2.01, 1.60],
        [1.34, 1.08, 0.80],
    ]
    for j, p1 in enumerate(pos_a1):
        for k, p2 in enumerate(pos_a2):
            cost = C_val[j, k]
            color = cmap_c(norm_c(cost))
            dist_w = D_val[j, k] * 3.0 + 2.0
            ax_net.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, alpha=0.85, linestyle='-', linewidth=dist_w, zorder=2)
            
            text_x = 2.15
            text_y = p1[1] + (text_x - p1[0]) / (p2[0] - p1[0]) * (p2[1] - p1[1]) + 0.08
            ax_net.text(textposx_a1a2[j][k], textposy_a1a2[j][k], f'$c_{{{j}{k}}}$', color='black', 
                    fontsize=11, ha='center', va='bottom', zorder=4)

    # 2. 绘制右侧图注
    # 绘制第一行图注内容 (在 ax_side)
    ax_side.set_xlim(0, 1); ax_side.set_ylim(0, 1)
    ax_side.text(0.5, 0.93, 'Link Attributes', ha='center', fontweight='bold', fontsize=11)
    
    # ----- 构建第一个长方形 (b_ij & h_ij) -----
    # 增加 inset_axes 的 width，使其变宽变粗
    cb_ax1 = ax_side.inset_axes([0.20, 0.23, 0.18, 0.60]) 
    gradient_b = np.linspace(v_b_min, v_b_max, 256).reshape(-1, 1)
    cb_ax1.imshow(gradient_b, aspect='auto', origin='lower', 
                  extent=[h_min, h_max, v_b_min, v_b_max], cmap=cmap_b)
    
    # X轴表示宽度刻度，Y轴表示颜色刻度
    cb_ax1.set_xticks([h_min, h_max])
    cb_ax1.set_yticks(np.linspace(v_b_min, v_b_max, 4))
    cb_ax1.xaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    cb_ax1.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    # --- 核心布局：数值在左/下，字母在右/上 ---
    cb_ax1.xaxis.tick_bottom()              # 数值刻度保持在下方
    cb_ax1.xaxis.set_label_position('top')  # 字母标签 h_ij 移到上方
    cb_ax1.yaxis.tick_left()                # 数值刻度保持在左侧
    cb_ax1.yaxis.set_label_position('right')# 字母标签 b_ij 移到右侧
    cb_ax1.tick_params(axis='both', which='major', labelsize=8, pad=1.2)
    cb_ax1.set_xlabel(r'$h_{ij}$', fontsize=11, labelpad=5)
    cb_ax1.set_ylabel(r'$b_{ij}$', fontsize=11, labelpad=8, rotation=0, va='center')

    # ----- 构建第二个长方形 (c_jk & d_jk) -----
    cb_ax2 = ax_side.inset_axes([0.65, 0.23, 0.18, 0.60]) 
    gradient_c = np.linspace(v_c_min, v_c_max, 256).reshape(-1, 1)
    cb_ax2.imshow(gradient_c, aspect='auto', origin='lower', 
                  extent=[d_min, d_max, v_c_min, v_c_max], cmap=cmap_c)
    
    cb_ax2.set_xticks([d_min, d_max])
    cb_ax2.set_yticks(np.linspace(v_c_min, v_c_max, 4))
    cb_ax2.xaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    cb_ax2.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    # --- 核心布局：数值在左/下，字母在右/上 ---
    cb_ax2.xaxis.tick_bottom()              # 数值刻度保持在下方
    cb_ax2.xaxis.set_label_position('top')  # 字母标签 d_jk 移到上方
    cb_ax2.yaxis.tick_left()                # 数值刻度保持在左侧
    cb_ax2.yaxis.set_label_position('right')# 字母标签 c_jk 移到右侧
    cb_ax2.tick_params(axis='both', which='major', labelsize=8, pad=1.2)
    cb_ax2.set_xlabel(r'$d_{jk}$', fontsize=11, labelpad=5)
    cb_ax2.set_ylabel(r'$c_{jk}$', fontsize=11, labelpad=8, rotation=0, va='center')

    # 加粗长方形的边框线
    for ax in[cb_ax1, cb_ax2]:
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)

def plot_flow_conservation(ax_net, ax_side, pos_d, pos_a1, pos_a2, width):
    """图2: 绘制第二行 (左侧网络 + 右侧图例)"""
    draw_stage_boxes(ax_net, width, is_top=False)
    draw_nodes(ax_net, pos_d, pos_a1, pos_a2, d_colors=colors)
    
    active_m = {(0, 0): 1.0, (1, 1): 1.0, (2, 1): 1.0, (3, 2): 1.0}
    active_s = {(0, 0): 0.6, (1, 1): 0.24, (2, 1): 0.48, (3, 2): 0.3}
    active_n = {
        (0, 0, 0): (0.17, (2.40, 3.02)),
        (0, 0, 2): (0.23, (1.90, 2.60)),
        (1, 1, 0): (0.20, (2.75, 2.35)),
        (1, 1, 1): (0.26, (2.60, 2.05)),
        (1, 1, 2): (0.30, (2.18, 1.60)),
        (2, 1, 0): (0.52, (2.40, 2.53)),
        (3, 2, 1): (0.30, (2.10, 1.16)),
        (3, 2, 2): (0.40, (2.20, 0.80))
    }
    
    base_w = 7.5
    
    # 1. 绘制左侧网络流
    textposx_da1 = [
        [0.62, 0.60, 0.20],
        [0.29, 0.48, 0.44],
        [0.28, 0.45, 0.42],
        [0.23, 0.48, 0.60]
    ]
    textposy_da1 = [
        [3.36, 2.99, 2.85],
        [2.58, 2.40, 2.11],
        [1.88, 1.39, 1.35],
        [1.00, 0.73, 0.40]
    ]
    for i, p1 in enumerate(pos_d):
        for j, p2 in enumerate(pos_a1):
            if (i, j) in active_m:
                ax_net.plot([p1[0], p2[0]], [p1[1], p2[1]], color=colors[i], linestyle='-', linewidth=base_w, zorder=3)
                ax_net.text(textposx_da1[i][j], textposy_da1[i][j], f'$m_{{{i}{j}}}$', color='black', fontsize=11, ha='center', va='bottom')
            else:
                ax_net.plot([p1[0], p2[0]], [p1[1], p2[1]], color='gray', linestyle='--', linewidth=1.2, alpha=0.9, zorder=1)

    for (i, j), s_val in active_s.items():
        start_pos = pos_a1[j]
        offset_x = 0
        if j == 1: 
            if i == 1: offset_x = -0.15
            elif i == 2: offset_x = 0.15
            elif i == 3: offset_x = 0.15
            
        sink_x = start_pos[0] + offset_x
        sink_y = start_pos[1] - 0.5
        
        ax_net.plot([sink_x, sink_x], [start_pos[1]-0.11, sink_y], color=colors[i], linestyle='-', linewidth=base_w*s_val, zorder=3)
        ax_net.plot(sink_x, sink_y, marker='x', color='black', markersize=8, markeredgewidth=2.3, zorder=4)
        ax_net.text(sink_x - 0.22, sink_y - 0.04, f'$s_{{{i}{j}}}$', color='black', fontsize=11)

    # 3. 绘制阶段间流 (n_ijk) - 处理重叠曲线
    # 先按 (j, k) 归类流
    jk_connections = {}
    for (i, j, k), (val, (posx, posy)) in active_n.items():
        if (j, k) not in jk_connections:
            jk_connections[(j, k)] = []
        jk_connections[(j, k)].append((i, val, posx, posy))

    for (j, k), flows in jk_connections.items():
        p1 = pos_a1[j]
        p2 = pos_a2[k]
        
        # 如果该节点对只有一个流，弧度为0（直线），否则分配不同弧度
        for idx, (i, val, tx, ty) in enumerate(flows):
            if len(flows) == 1:
                rad = 0.0
            else:
                rad = 0.15 * (1 if idx % 2 == 0 else -1) * ((idx // 2) + 1)
            # 使用 FancyArrowPatch 绘制曲线
            arrow = FancyArrowPatch(
                p1, p2,
                connectionstyle=f"arc3,rad={rad}",
                color=colors[i],
                linewidth=base_w * val,
                arrowstyle='-',  # 只是流线，不需要箭头；若需箭头可改为 '->'
                alpha=0.9,
                zorder=3
            )
            ax_net.add_patch(arrow)
            ax_net.text(tx, ty, f'$n_{{{i}{j}{k}}}$', color='black', 
                        fontsize=11, ha='center', va='bottom', zorder=4)

    # 绘制背景虚线（未使用的路径）
    for j, p1 in enumerate(pos_a1):
        for k, p2 in enumerate(pos_a2):
            if (j, k) not in jk_connections:
                ax_net.plot([p1[0], p2[0]], [p1[1], p2[1]], color='gray', linestyle='--', linewidth=1.3, alpha=0.9, zorder=1)

    # 绘制第二行图注内容 (在 ax_side)
    ax_side.set_xlim(0, 1); ax_side.set_ylim(0, 1)
    sep_style = {'color': 'gray', 'linestyle': '--', 'linewidth': 0.8, 'alpha': 0.6}
    ax_side.plot([0.05, 0.94], [1.06, 1.06], **sep_style, clip_on=False) # 略高于 1.0 以封顶
    ax_side.plot([0.05, 0.94], [0.695, 0.695], **sep_style) 
    # --- 1. 节点类型 (Node Types) ---
    ax_side.text(0.5, 0.98, 'Node Types', ha='center', fontweight='bold', fontsize=11)
    top_pos, width_y = 0.89, 0.12
    # 蓝色方框 - 防御者 (Defender)
    ax_side.scatter(0.25, top_pos, s=120, c='#1f77b4', marker='s', edgecolors='black', linewidths=1.2, zorder=5)
    ax_side.text(0.45, top_pos, 'Defender', va='center', fontsize=9.5)
    # 红色圆形 - 进攻者 (Attacker)
    ax_side.scatter(0.25, top_pos-width_y, s=160, c='#d62728', marker='o', edgecolors='black', linewidths=1.2, zorder=5)
    ax_side.text(0.45, top_pos-width_y, 'Attacker', va='center', fontsize=9.5)
    # --- 2. 流类型 (Flow Types) ---
    ax_side.text(0.5, 0.61, 'Flow Types', ha='center', fontweight='bold', fontsize=11)
    top_pos, width_y = 0.52, 0.12
    y_pos =[top_pos, top_pos-width_y, top_pos-width_y*2, top_pos-width_y*3]
    labels = ['Active', 'Transition', 'Sink', 'Zero Flow']
    for idx, (y, label) in enumerate(zip(y_pos, labels)):
        if idx == 0: ax_side.plot([0.15, 0.35],[y, y], color='#2ca02c', linewidth=base_w*0.9)
        elif idx == 1: ax_side.plot([0.15, 0.35],[y, y], color='#2ca02c', linewidth=base_w*0.6)
        elif idx == 2: 
            ax_side.plot([0.15, 0.35],[y, y], color='#2ca02c', linewidth=base_w*0.6)
            ax_side.plot(0.38, y, marker='x', color='black', markersize=8, markeredgewidth=2.3)
        elif idx == 3: ax_side.plot([0.15, 0.35],[y, y], color="#747474", linestyle=(0, (1.4, 0.6)), linewidth=base_w*0.8)
        ax_side.text(0.45, y, label, va='center', fontsize=9.5)


def main():
    # 使用稍微宽一点的画板 (7 x 7.5)，方便左右排布
    fig = plt.figure(figsize=(6.5, 6.8))
    
    # 核心修改：使用 GridSpec 将画板切分为 2行 x 2列
    # 左列放网络 (宽3.5份)，右列放图例 (宽1份)
    gs = fig.add_gridspec(2, 2, width_ratios=[3.0, 0.90], height_ratios=[1, 1], wspace=-0.21, hspace=-0.07)
    
    # 核心步骤：创建一个跨越 0 和 1 行的子图作为大背景框
    ax_big_box = fig.add_subplot(gs[:, 1])
    ax_big_box.axis('off') 
    ax_big_box.set_xticks([]); ax_big_box.set_yticks([])
    # 绘制统一的方框
    rect = Rectangle((0.0, 0.05), 0.98, 0.95, transform=ax_big_box.transAxes, 
                     linewidth=0.6, edgecolor='gray', facecolor='#f9f9f9', zorder=0)
    ax_big_box.add_patch(rect)
    
    # 网络子图
    ax1_net = fig.add_subplot(gs[0, 0])
    ax2_net = fig.add_subplot(gs[1, 0])

    # 内容子图 (放在大背景框之上)
    ax1_side = fig.add_subplot(gs[0, 1], frameon=False)
    ax2_side = fig.add_subplot(gs[1, 1], frameon=False)
    ax1_side.set_xticks([]); ax1_side.set_yticks([])
    ax2_side.set_xticks([]); ax2_side.set_yticks([])
    
    width = 1.5
    pos_d =[(0, 3.5), (0, 2.5), (0, 1.5), (0, 0.5)]
    pos_a1 =[(width, 3.0), (width, 2.0), (width, 1.0)]
    pos_a2 =[(2*width, 3.0), (2*width, 2.0), (2*width, 1.0)]
    
    # 强制让左右网络具有完全相同的边界限制
    for ax in [ax1_net, ax2_net]:
        ax.set_xlim(-0.4, 4.0)
        ax.set_ylim(-0.2, 3.9)
        
    plot_model_formulation(ax1_net, ax1_side, pos_d, pos_a1, pos_a2, width)
    plot_flow_conservation(ax2_net, ax2_side, pos_d, pos_a1, pos_a2, width)
    
    # 定义公式文本
    formula_text = r"Balance: $\;\;\mathbf{m}_i \;\; = \;\; \mathbf{s}_i \;\; + \;\; \mathbf{N}_i \mathbf{1}$"
    # 在 ax2_net 上方放置公式
    # x=1.5 是 A1 列的位置，y=4.2 略高于节点区域
    formula_x, formula_y = 1.45, 3.8 
    bbox_props = dict(
        boxstyle="round,pad=0.3",  # 圆角矩形，pad表示文字与边框的距离
        ec="#666666",            # 边框颜色 (Edge Color)
        fc="#fdfdfd",            # 背景填充颜色 (Face Color)，略带一点灰更具高级感
        ls="--",                   # 虚线样式 (Line Style)
        lw=1.0,                    # 线宽 (Line Width)
        alpha=0.9                  # 透明度
    )
    ax2_net.text(formula_x, formula_y, formula_text, fontsize=13, ha='center', fontweight='bold', zorder=2, bbox=bbox_props)

    heavy_arrow_props = dict(
        arrowstyle="->,head_length=0.5,head_width=0.38", 
        color='black',
        linewidth=3.5,      # 建议 3.0-4.0 之间，配合 mutation_scale 效果最好
        mutation_scale=12,  # 关键：这个值越大，箭头头部的三角形就越醒目
        alpha=1.0,
        zorder=7
    )
    ax2_net.annotate("", xy=(0.70, 3.45), xytext=(formula_x-0.22, formula_y-0.03),
                     arrowprops=dict(**heavy_arrow_props, connectionstyle="arc3,rad=0.1"), zorder=7)
    ax2_net.annotate("", xy=(1.30, 2.51), xytext=(formula_x+0.25, formula_y-0.02),
                     arrowprops=dict(**heavy_arrow_props, connectionstyle="arc3,rad=0.6"), zorder=7)
    # n_000 位置 (2.40, 3.02), n_002 位置 (1.90, 2.60)
    draw_bifurcated_arrow(
        ax2_net, 
        start_pos=(formula_x + 0.8, formula_y-0.04),    # 从公式 Ni1 附近开始
        mid_pos=(2.2, 3.6),                        # 分叉点
        end_pos1=(2.3, 3.1),                     # 指向 n_000
        end_pos2=(1.8, 2.75),                     # 指向 n_002
        heavy_arrow_props=heavy_arrow_props
    )
    
    # 调整边缘空白防切割
    plt.subplots_adjust(left=0.05, right=0.90, top=0.95, bottom=0.1)
    
    plt.savefig("Swarm_Flow_Optimization.pdf", format='pdf', bbox_inches='tight', dpi=300)
    plt.show()

if __name__ == "__main__":
    main()