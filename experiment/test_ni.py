import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ==========================================
# 0. 画布与字体设置 (适配 IEEE)
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] =['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix' 
plt.rcParams['axes.unicode_minus'] = False

def compute_total_prob(h_list):
    """计算目标被摧毁的总概率 p_j"""
    fail_prob = 1.0
    for h in h_list:
        fail_prob *= (1 - h)
    return 1 - fail_prob

def compute_s_ij(h_i, h_list, p_j):
    """计算单个无人机 i 的消耗概率 s_ij"""
    denominator = sum(h_list)
    if denominator == 0:
        return 0
    return (h_i / denominator) * p_j

def solve_subproblem_V_i(residual_flow, C_i, gamma):
    """
    使用注水法 (Water-filling / Bisection) 求解 V_i 子问题
    基于 KKT 条件的解析求解，速度远快于 scipy.optimize.minimize (SLSQP)
    
    优化目标: min <C_i, N_i> + (gamma/2) * ||N_i||^2
    约束条件: sum(N_i) = residual_flow, 0 <= N_i <= 1
    """
    num_targets = len(C_i)
    
    # --- 1. 边界与容错处理 ---
    # 确保剩余流在物理可行域内 (处理可能的浮点数截断误差)
    residual_flow = np.clip(residual_flow, 0.0, num_targets)
    
    if residual_flow == 0.0:
        N_opt = np.zeros(num_targets)
        return 0.0, N_opt
    elif residual_flow == num_targets:
        N_opt = np.ones(num_targets)
        obj_val = np.dot(C_i, N_opt) + (gamma / 2.0) * np.sum(N_opt**2)
        return obj_val, N_opt

    # --- 2. 基于 KKT 条件的二分查找水位 (Lagrange Multiplier) ---
    # 根据 KKT 条件对目标函数求导：C_i + gamma * N_i - lambda = 0
    # 考虑 0 <= N_i <= 1 的约束后，最优分配为：
    # N_i(lambda) = clip( (lambda - C_i) / gamma, 0, 1 )
    
    # 寻找一个完美的 lambda，使得 sum(N_i(lambda)) == residual_flow
    lambda_low = np.min(C_i)             # 水位下限：N_i 刚好全为 0 的水位
    lambda_high = np.max(C_i) + gamma    # 水位上限：N_i 刚好全为 1 的水位
    
    # 执行二分查找 (对于双精度浮点数，60次迭代足以收敛到极高精度)
    for _ in range(60):
        lambda_mid = (lambda_low + lambda_high) / 2.0
        # Numpy 向量化计算当前水位下的概率流分配
        N_mid = np.clip((lambda_mid - C_i) / gamma, 0.0, 1.0)
        
        # 判断总流量
        if np.sum(N_mid) < residual_flow:
            lambda_low = lambda_mid
        else:
            lambda_high = lambda_mid
            
    # --- 3. 求解最终结果 ---
    lambda_opt = (lambda_low + lambda_high) / 2.0
    N_opt = np.clip((lambda_opt - C_i) / gamma, 0.0, 1.0)
    
    # --- 4. 计算目标函数值并返回 ---
    obj_val = np.dot(C_i, N_opt) + (gamma / 2.0) * np.sum(N_opt**2)
    
    return obj_val, N_opt

# def solve_subproblem_V_i(residual_flow, C_i, gamma):
#     """
#     求解你论文中的 V_i 子问题:
#     min <C_i, N_i> + (gamma/2) * ||N_i||^2
#     s.t. sum(N_i) = residual_flow, 0 <= N_i <= 1
#     """
#     num_targets = len(C_i)
    
#     # 目标函数
#     def objective(N_i):
#         return np.dot(C_i, N_i) + (gamma / 2.0) * np.sum(N_i**2)
    
#     # 约束条件: sum(N_i) == residual_flow
#     def constraint_sum(N_i):
#         return np.sum(N_i) - residual_flow
    
#     cons = {'type': 'eq', 'fun': constraint_sum}
#     # 边界约束: 0 <= N_i <= 1
#     bounds =[(0, 1) for _ in range(num_targets)]
    
#     # 初始猜测 (均分流)
#     N_0 = np.ones(num_targets) * (residual_flow / num_targets)
    
#     # 求解二次规划
#     res = minimize(objective, N_0, method='SLSQP', bounds=bounds, constraints=cons)
    
#     return res.fun, res.x

# ====================================================
# 验证实验：不断增加选择同一个目标 j 的我方无人机数量
# ====================================================
if __name__ == "__main__":
    # 实验参数设置
    h_value = 0.6  # 假设单架无人机对目标的命中/拦截概率为 0.6
    max_drones = 12 # 测试 1 到 10 架无人机扎堆的情况
    
    # 假设这架无人机如果存活，有 3 个潜在的次级目标 k 可以去，且转移成本 C_i 如下：
    C_i = np.array([2.0, 1.2, 1.4]) 
    gamma = 4.0 # 拥挤/正则化系数
    
    num_drones_list = list(range(1, max_drones + 1))
    p_j_list =[]
    s_ij_list = []
    residual_flow_list =[]
    V_i_list =[]
    
    print(f"{'无人机数量':<10} | {'总摧毁率(p_j)':<15} | {'消耗率(s_ij)':<15} | {'剩余流(N_i*1)':<15} | {'二次成本(V_i)':<15}")
    print("-" * 75)
    
    for n in num_drones_list:
        # 当前有 n 架无人机选择了目标 j
        h_list = [h_value] * n
        
        # 1. 计算总概率 p_j
        p_j = compute_total_prob(h_list)
        p_j_list.append(p_j)
        
        # 2. 计算无人机 i 的消耗概率 s_ij
        s_ij = compute_s_ij(h_value, h_list, p_j)
        s_ij_list.append(s_ij)
        
        # 3. 计算流平衡中的剩余流 (m_ij - s_ij)，假设无人机 i 必然选择了目标 j，所以 m_ij = 1
        residual_flow = 1.0 - s_ij
        residual_flow_list.append(residual_flow)
        
        # 4. 求解 V_i
        V_i, opt_N_i = solve_subproblem_V_i(residual_flow, C_i, gamma)
        V_i_list.append(V_i)
        
        print(f"{n:<12} | {p_j:<17.4f} | {s_ij:<17.4f} | {residual_flow:<17.4f} | {V_i:<15.4f}")

    # ====================================================
    # 绘图展示
    # ====================================================
    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    color = 'tab:blue'
    ax1.set_xlabel('Number of Defenders Assigned to Target $j$', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Probabilities ($p_j$, $c_{ij}$)', color=color, fontsize=12, fontweight='bold')
    ax1.plot(num_drones_list, p_j_list, 'b--^', linewidth=2.4, markersize=9, label='Total Kill Prob $p_j$')
    ax1.plot(num_drones_list, s_ij_list, 'b-o', linewidth=2.4, markersize=9, label='Individual Consump $c_{ij}$')
    ax1.plot(num_drones_list, residual_flow_list, 'c-s', linewidth=2.4, markersize=9, label='Residual Flow $1 - c_{ij}$')
    ax1.set_ylim(0.0, 1.2)
    ax1.tick_params(axis='y', labelcolor=color, labelsize=11)
    ax1.tick_params(axis='x', labelsize=12)
    ax1.grid(True, linestyle=':')
    ax1.legend(loc='upper left')

    # 使用双 Y 轴展示代价 V_i
    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('Transition Cost $V_i$', color=color, fontsize=12, fontweight='bold')  
    ax2.plot(num_drones_list, V_i_list, 'r-*', linewidth=2.4, markersize=11, label='Cost Penalty $V_i$')
    ax2.set_ylim(0.0, 2.5)
    ax2.tick_params(axis='y', labelcolor=color, labelsize=11) 
    ax2.legend(loc='upper right')

    plt.title("Marginal Effect & Transition Cost Penalty Verification", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig("transition_cost.pdf", format='pdf', bbox_inches='tight')
    plt.show()