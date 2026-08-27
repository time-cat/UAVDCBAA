import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 0. 画布与字体设置 (适配 IEEE)
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix' 
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 整理数据 (每行严格包含 7 个数据点)
# ==========================================
data_dfmc_12att = np.array([
    [8, 9, 9, 8, 9, 7, 8],
    [11, 9, 10, 10, 9, 9, 11],
    [10, 11, 9, 10, 11, 11, 10],
    [11, 11, 10, 11, 11, 10, 12],
    [10, 11, 12, 11, 11, 11, 11],
    [11, 12, 12, 11, 11, 11, 12],
    [11, 12, 12, 11, 11, 12, 11],
    [12, 12, 12, 12, 11, 11, 11],
    [12, 12, 12, 12, 11, 11, 11]
])

data_dcbaa2_12att = np.array([
    [8, 9, 8, 8, 9, 7, 8],
    [10, 9, 9, 11, 8, 9, 9],
    [10, 9, 8, 10, 10, 11, 10],
    [11, 10, 9, 11, 10, 10, 11],
    [10, 11, 11, 11, 10, 11, 10],
    [11, 12, 12, 10, 11, 10, 11],
    [11, 11, 11, 12, 11, 10, 11],
    [12, 12, 10, 11, 10, 12, 11],
    [12, 12, 11, 11, 10, 11, 11]
])

data_dcbaa_12att = np.array([
    [9, 9, 7, 8, 8, 8, 9],
    [9, 8, 8, 10, 7, 9, 9],
    [11, 8, 8, 9, 9, 10, 9],
    [10, 11, 9, 10, 9, 10, 10],
    [9, 11, 10, 10, 9, 11, 10],
    [11, 11, 12, 9, 10, 10, 10],
    [10, 11, 10, 11, 11, 10, 11],
    [11, 12, 9, 10, 10, 10, 11],
    [11, 10, 11, 10, 10, 11, 11]
])

data_dfmc_n_vs_n = np.array([
    [8, 9, 9, 8, 9, 7, 8],
    [10, 12, 10, 10, 9, 11, 10],
    [13, 14, 16, 15, 14, 14, 15],
    [17, 18, 17, 18, 16, 17, 19],
    [19, 20, 19, 18, 20, 21, 19],
    [21, 20, 22, 20, 21, 22, 21],
    [23, 23, 24, 22, 23, 24, 23],
    [25, 26, 25, 24, 27, 26, 25],
    [27, 28, 26, 29, 27, 28, 27]
])

# 横坐标节点 (Scale / N defenders)
x_ticks = np.array([12, 15, 18, 21, 24, 27, 30, 33, 36])

# ==========================================
# 2. 计算平均值、标准差与拦截率指标
# ==========================================
mean_dfmc_12att   = np.mean(data_dfmc_12att, axis=1)
mean_dcbaa2_12att = np.mean(data_dcbaa2_12att, axis=1)
mean_dcbaa_12att  = np.mean(data_dcbaa_12att, axis=1)
mean_dfmc_n_vs_n  = np.mean(data_dfmc_n_vs_n, axis=1)

# 计算标准差 (用作误差棒长度)
std_dfmc_12att   = np.std(data_dfmc_12att, axis=1) / 3
std_dcbaa2_12att = np.std(data_dcbaa2_12att, axis=1) / 3
std_dcbaa_12att  = np.std(data_dcbaa_12att, axis=1) / 3

# 右侧 Y 轴的拦截率
rate_dfmc_n_vs_n  = mean_dfmc_n_vs_n / x_ticks

# ==========================================
# 3. 错开横坐标以避免误差棒重叠 (Jittering)
# ==========================================
# 跨度为 3，因此错开 0.35 可以在视觉上清晰分开，又不会偏离真实刻度太多
shift = 0.0
x_dfmc   = x_ticks - shift
x_dcbaa2 = x_ticks
x_dcbaa  = x_ticks + shift

# ==========================================
# 4. 绘图展示 (双 Y 轴)
# ==========================================
fig, ax1 = plt.subplots(figsize=(8, 4.5))

# --- 定义更具辨识度的学术配色 ---
color_ours_left  = '#1F77B4'    # 经典科技蓝 (突出我方算法)
color_dcbaa2     = '#FF7F0E'    # 暖阳橙 (对比算法 1)
color_dcbaa      = '#555555'    # 优雅深灰 (对比算法 2)
color_rate_right = '#D62728'    # 学术深红 (右侧 Y 轴趋势)

# --- 左侧 Y 轴：绘制前三条固定攻击者的曲线 ---
ax1.set_xlabel('Number of Defenders / Swarm Size ($N$)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Intercepted Intruders', color='black', fontsize=12, fontweight='bold')

# 绘制带误差棒折线 (使用微调后的 X 坐标、白底 Marker 和略透明的误差棒)
l1 = ax1.errorbar(x_dfmc, mean_dfmc_12att, yerr=std_dfmc_12att, 
                  color=color_ours_left, marker='o', linestyle='-', linewidth=2.4, 
                  markersize=8, markerfacecolor='white', markeredgewidth=2,
                  capsize=3.5, elinewidth=1.0, ecolor=color_ours_left, alpha=0.9,
                  label='DFMC (Ours): 12 Intruders vs. $N$ Defenders')

l2 = ax1.errorbar(x_dcbaa2, mean_dcbaa2_12att, yerr=std_dcbaa2_12att, 
                  color=color_dcbaa2, marker='s', linestyle='-', linewidth=2.4, 
                  markersize=8, markerfacecolor='white', markeredgewidth=2,
                  capsize=3.5, elinewidth=1.0, ecolor=color_dcbaa2, alpha=0.9,
                  label='MTCBAA: 12 Intruders vs. $N$ Defenders')

l3 = ax1.errorbar(x_dcbaa, mean_dcbaa_12att, yerr=std_dcbaa_12att, 
                  color=color_dcbaa, marker='^', linestyle='-', linewidth=2.4, 
                  markersize=8, markerfacecolor='white', markeredgewidth=2,
                  capsize=3.5, elinewidth=1.0, ecolor=color_dcbaa, alpha=0.9,
                  label='DCBAA: 12 Intruders vs. $N$ Defenders')

ax1.set_ylim(7.8, 12.2) # 适当放宽上下限，使数据整体居中，避免触顶或触底
ax1.tick_params(axis='y', labelcolor='black', labelsize=11)
ax1.tick_params(axis='x', labelsize=12)
ax1.set_xticks(x_ticks)

# 绘制浅色背景网格
ax1.grid(True, linestyle='--', color='#E2E8F0', linewidth=0.6, alpha=0.6)

# --- 右侧 Y 轴：绘制第 4 条同增同减曲线 (拦截率指标) ---
ax2 = ax1.twinx()  
ax2.set_ylabel('Interception Rate', color=color_rate_right, fontsize=12, fontweight='bold')  

l4, = ax2.plot(x_ticks, rate_dfmc_n_vs_n, color=color_rate_right, marker='D', 
              linestyle='--', linewidth=2.0, markersize=6, markerfacecolor='white', markeredgewidth=2,
              label='DFMC (Ours): $N$ Intruders vs. $N$ Defenders', alpha=0.6)

ax2.set_ylim(0.5, 1.05)
ax2.tick_params(axis='y', labelcolor=color_rate_right, labelsize=11) 

# --- 分离图注（左边放左轴图例，右边放右轴图例） ---
ax1.legend(handles=[l1[0], l2[0], l3[0]], 
           labels=[
               'DFMC (Ours): 12 Intruders vs. $N$ Defenders', 
               'MTCBAA: 12 Intruders vs. $N$ Defenders', 
               'DCBAA: 12 Intruders vs. $N$ Defenders'
           ],
           loc='upper left', fontsize=9, 
           edgecolor='#D3D3D3', facecolor='white', framealpha=0.9)

ax2.legend(handles=[l4], loc='lower right', fontsize=9, 
           edgecolor='#D3D3D3', facecolor='white', framealpha=0.9)

plt.title("Performance Comparison with Different Scale Scenarios", fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig("intercept_performance.pdf", format='pdf', bbox_inches='tight')
plt.show()