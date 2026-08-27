import numpy as np
import matplotlib.pyplot as plt
import pickle
from matplotlib.colors import LinearSegmentedColormap

# ==========================================
# 0. 画布与字体设置 (适配 IEEE 论文发表)
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix' 
plt.rcParams['axes.unicode_minus'] = False

def load_model_and_data(model_path="intercept_model.pkl"):
    """加载KNN Pipeline并提取、反向转换出原始训练数据"""
    with open(model_path, "rb") as f:
        pipeline = pickle.load(f)
    try:
        # 分别提取 StandardScaler 和 KNN
        scaler = pipeline.named_steps['standardscaler']
        knn = pipeline.named_steps['kneighborsregressor']
        # KNN 内部保存的是标准化后的 X
        X_scaled = knn._fit_X
        y = knn._y
        # 利用 Scaler 将标准化后的数据逆转换回 真实物理尺度 (米, 弧度)
        X_raw = scaler.inverse_transform(X_scaled)
    except AttributeError:
        raise Exception("无法从模型中提取原始数据。")
        
    return pipeline, X_raw, y

def plot_raw_data_analysis(X, y):
    """
    可视化 1：原始数据分析
    展示特征与拦截结果（成功/失败）的分布关系
    """
    d_gs = X[:, 0]
    d_me = X[:, 1]
    angle_rad = X[:, 2]
    
    success_mask = (y == 1)
    fail_mask = (y == 0)

    fig = plt.figure(figsize=(18, 5))
    plt.subplots_adjust(wspace=0.3)

    # ==========================================
    # 子图1: 进攻机距基站距离 vs 防御机距进攻机距离 散点图
    # ==========================================
    ax1 = fig.add_subplot(131)
    ax1.scatter(d_gs[fail_mask], d_me[fail_mask], c='red', alpha=0.3, label='Failed (0)', s=10)
    ax1.scatter(d_gs[success_mask], d_me[success_mask], c='blue', alpha=0.3, label='Success (1)', s=10)
    ax1.set_xlabel('d_gs: Intruder to GS Dist (m)')
    ax1.set_ylabel('d_me: Defender to Intruder Dist (m)')
    ax1.set_title('Raw Data: Distances vs Intercept Outcome')
    ax1.legend()

    # ==========================================
    # 子图2: 态势夹角分布直方图 (替代 Seaborn 的 KDE)
    # ==========================================
    ax2 = fig.add_subplot(132)
    bins = np.linspace(0, np.pi, 30)
    ax2.hist(angle_rad[fail_mask], bins=bins, density=True, color='red', alpha=0.5, label='Failed')
    ax2.hist(angle_rad[success_mask], bins=bins, density=True, color='blue', alpha=0.5, label='Success')
    ax2.set_xlabel('Angle (rad) [0=Tail Chase, $\pi$=Head-on]')
    ax2.set_ylabel('Probability Density')
    ax2.set_title('Raw Data: Angle Distribution')
    ax2.legend()

    # ==========================================
    # 子图3: 统计胜率（离散化网格概率，替代 Seaborn 的 histplot）
    # ==========================================
    ax3 = fig.add_subplot(133)
    
    # 设定统计的边界和网格数量
    grid_bins = 50
    range_limits = [[d_gs.min(), d_gs.max()], [d_me.min(), d_me.max()]]
    
    # 计算每个网格内的成功次数和总次数
    H_success, xedges, yedges = np.histogram2d(d_gs[success_mask], d_me[success_mask], bins=grid_bins, range=range_limits)
    H_total, _, _ = np.histogram2d(d_gs, d_me, bins=grid_bins, range=range_limits)
    
    # 计算胜率 (忽略除零警告，没有数据的地方设为 NaN)
    with np.errstate(divide='ignore', invalid='ignore'):
        H_rate = H_success / H_total
        H_rate[H_total == 0] = np.nan  
        
    # pcolormesh 要求传入的矩阵形状是 (y_bins, x_bins)，所以对 H_rate 转置
    mesh = ax3.pcolormesh(xedges, yedges, H_rate.T, cmap='RdYlBu', vmin=0.0, vmax=1.0)
    
    ax3.set_xlabel('d_gs (m)')
    ax3.set_ylabel('d_me (m)')
    ax3.set_title('Empirical Success Rate in Bins')
    
    # 添加颜色条
    cbar = fig.colorbar(mesh, ax=ax3)
    cbar.set_label('Success Rate')

    plt.suptitle("Raw Trajectory Data Analysis", fontsize=16)
    plt.savefig("raw_data_analysis.png", dpi=300)
    plt.show()

def plot_model_predictions(knn_model):
    """
    可视化 2：模型拟合效果（预测平面图）
    固定几个典型的夹角，展示(d_gs, d_me)平面的拦截概率热力图
    """
    # 生成测试网格
    grid_d_gs = np.linspace(0, 5, 100)
    grid_d_me = np.linspace(0, 5, 100)
    D_GS, D_ME = np.meshgrid(grid_d_gs, grid_d_me)
    
    # 我们选择三个典型角度进行展示
    # 0:    迎头痛击
    # pi/2: 侧向切入
    # pi:   追尾
    angles_to_test = [0, np.pi/2, np.pi]
    titles = ['Intercept Prob (Head-on)', 'Intercept Prob (Flanking)', 'Intercept Prob (Tail Chase)']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.subplots_adjust(wspace=0.23)
    plt.subplots_adjust(left=0.05, right=0.96, bottom=0.08, top=0.92)
    
    # 自定义一个从红(0)到绿(1)的颜色映射
    cmap = LinearSegmentedColormap.from_list('prob_map', ['#d7191c', '#ffffbf', '#1a9641'])

    for ax, angle, title in zip(axes, angles_to_test, titles):
        # 展平以便输入模型
        grid_points = np.c_[D_GS.ravel() * 1000, D_ME.ravel() * 1000, np.full(D_GS.size, angle)] 
        
        # 预测概率
        probs = knn_model.predict(grid_points)
        probs = np.clip(probs, 0.01, 0.99)
        PROBS = probs.reshape(D_GS.shape)
        
        # 绘制等高线热力图
        contour = ax.contourf(D_GS, D_ME, PROBS, levels=np.linspace(0, 1, 21), cmap=cmap, alpha=1.0)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)  # 设置边框宽度，2.0 比较明显，你可以根据需要调整
            spine.set_edgecolor('black') # 确保颜色是黑色
        # 可选：如果你觉得刻度线也要加粗才协调，可以加上这一行
        ax.tick_params(labelsize=16, width=2.0) 

        # 加上几条辅助等高线
        ax.contour(D_GS, D_ME, PROBS, levels=[0.3, 0.6, 0.9], colors='k', linewidths=1.0, linestyles='-')
        
        ax.set_xlabel(r'$d_{js}$: Intruder to GCS Dist (km)', fontsize=18)
        ax.set_ylabel(r'$d_{ij}$: Defender to Intruder Dist (km)', fontsize=18)
        ax.set_title(title, fontsize=18)
        
        # 添加颜色条
        ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        cbar = plt.colorbar(contour, ax=ax, fraction=0.046, pad=0.04, ticks=ticks)
        cbar.ax.tick_params(labelsize=15, width=2)
        
    # 三张图趋势：
    # 1. 都从左上到右下，概率逐渐增大
    # 2. Head-on整体拦截更高，其次Intercept Prob，再其次Tail Chase
    # plt.suptitle("KNN Model Probabilistic Prediction Surfaces", fontsize=16)
    plt.savefig("model_predictions.pdf", format='pdf', bbox_inches='tight')

if __name__ == "__main__":
    try:
        print("Loading model and data...")
        model, X_raw, y_raw = load_model_and_data()
        print(f"Successfully loaded {len(X_raw)} samples.")
        
        # print("Generating Raw Data Visualization...")
        # plot_raw_data_analysis(X_raw, y_raw)
        
        print("Generating Model Predictions Visualization...")
        plot_model_predictions(model)
        
        print("Done! Check 'raw_data_analysis.png' and 'model_predictions.png'.")
    except Exception as e:
        print(f"Error: {e}")