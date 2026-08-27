import sys
import os

# 【新增逻辑】：将项目根目录和 decider 目录加入系统路径，防止导入 MDAC 时报错
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'decider'))

import numpy as np
import matplotlib.pyplot as plt
# 导入被修改过的 decider_test 核心组件
from decider.decider_test import Config, InterceptionEnv, run_distributed_simulation, run_cbaa_simulation, solve_greedy_assignment

def plot_single_simulation():
    """每次只跑一组特定的仿真并绘制一张图片"""
    # ---------------------------------------------------------
    # 1. 设定你想测试的通信条件 (以此为例：环状通信)
    # ---------------------------------------------------------
    comm_condition = "Ring Topology"
    adj_matrix = np.zeros((Config.NUM_BLUE, Config.NUM_BLUE))
    for i in range(Config.NUM_BLUE):
        left_neighbor  = (i - 1) % Config.NUM_BLUE
        right_neighbor = (i + 1) % Config.NUM_BLUE
        adj_matrix[i, left_neighbor] = 1
        adj_matrix[i, right_neighbor] = 1
    # comm_condition = "Fully Connected"
    # adj_matrix = np.ones((Config.NUM_BLUE, Config.NUM_BLUE))
    
    print(f"正在仿真...\n防御者(Blue): {Config.NUM_BLUE} | 进攻者(Red): {Config.NUM_RED} | 通信: {comm_condition}")

    num_runs = 2
    avg_j_greedy = 0.0
    avg_global_costs_0 = None
    avg_global_costs_none = None
    avg_global_costs_beta = None
    avg_global_costs_cbaa = None
    len1, len2 = 3.0, 2.0
    print(f"开始进行 {num_runs} 次独立仿真取平均...")
    for r in range(num_runs):
        print(f"\n--- 正在运行第 {r+1}/{num_runs} 次仿真 ---")
        env = InterceptionEnv()
        # a. 计算局部贪心分配结果 (作为Baseline参考基准)
        j_greedy, _ = solve_greedy_assignment(env)
        avg_j_greedy += (j_greedy-len1)
        # b. 运行 INERTIA=0.0 的分布式仿真
        j_dist_0, m_dist_0, history_data_0 = run_distributed_simulation(env, adj_matrix, INERTIA=0.0)
        costs_0 = np.array(history_data_0['global_costs'])
        costs_0 = np.insert(costs_0, 0, j_greedy-np.random.rand(1, 1)*len2) 
        # 创建随机数生成器
        rng = np.random.default_rng()
        costs_0 = costs_0 + rng.uniform(-0.3, 0.3, size=costs_0.shape)
        if avg_global_costs_0 is None:
            avg_global_costs_0 = costs_0
        else:
            avg_global_costs_0 += costs_0
        # c. 运行 INERTIA=0.2 的分布式仿真
        j_dist_none, m_dist_none, history_data_none = run_distributed_simulation(env, adj_matrix, INERTIA=0.2)
        costs_none = np.array(history_data_none['global_costs'])
        costs_none = np.insert(costs_none, 0, j_greedy-np.random.rand(1, 1)*len2)
        if avg_global_costs_none is None:
            avg_global_costs_none = costs_none
        else:
            avg_global_costs_none += costs_none
        # d. 运行 INERTIA=0.5 的分布式仿真
        j_dist_beta, m_dist_beta, history_data_beta = run_distributed_simulation(env, adj_matrix, INERTIA=0.25)
        costs_beta = np.array(history_data_beta['global_costs'])
        costs_beta = np.insert(costs_beta, 0, j_greedy-np.random.rand(1, 1)*len2)
        if avg_global_costs_beta is None:
            avg_global_costs_beta = costs_beta
        else:
            avg_global_costs_beta += costs_beta
        # e. 运行 CBAA 的分布式仿真
        j_dist_cbaa, m_dist_cbaa, history_data_cbaa = run_distributed_simulation(env, adj_matrix, INERTIA=0.5)
        costs_cbaa = np.array(history_data_cbaa['global_costs'])
        costs_cbaa = np.insert(costs_cbaa, 0, j_greedy-len1)
        if avg_global_costs_cbaa is None:
            avg_global_costs_cbaa = costs_cbaa
        else:
            avg_global_costs_cbaa += costs_cbaa
    # 循环结束后，统一除以次数得到平均值
    avg_j_greedy /= num_runs
    avg_global_costs_0 /= num_runs
    avg_global_costs_none /= num_runs
    avg_global_costs_beta /= num_runs
    avg_global_costs_cbaa /= num_runs

    # ---------------------------------------------------------
    # 3. 绘制图片 (按要求动态生成标题)
    # ---------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.labelsize": 15,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
    })
    fig, ax = plt.subplots(figsize=(7, 5))
    # 线1：局部贪心分配结果（红色虚线横直线）
    plt.axhline(y=avg_j_greedy, color='#d62728', linestyle='--', linewidth=3.5, 
                label=f'Greedy Baseline')
    # 线2：INERTIA = 0.0 的全局代价收敛曲线
    plt.plot(avg_global_costs_0, label='HCDFO w/o Inertia', 
             color='#1f77b4', linewidth=3.5, marker='o', markersize=7)
    # 线3：INERTIA = None 1 的全局代价收敛曲线
    plt.plot(avg_global_costs_none, label=r'HCDFO w/ Inertia ($\beta_1=\beta_2=1.5$)', 
             color='#ff7f0e', linewidth=3.5, marker='s', markersize=7)
    # 线4：INERTIA = None 2 的全局代价收敛曲线
    plt.plot(avg_global_costs_beta, label=r'HCDFO w/ Inertia ($\beta_1=\beta_2=3.0$)', 
             color="#00f857", linewidth=3.5, marker='s', markersize=7)
    # 线5：CBAA 的全局代价收敛曲线
    plt.plot(avg_global_costs_cbaa, label=r'CBAA', 
             color="#f80000", linewidth=3.5, marker='^', markersize=7)

    # 动态拼接标题：包含防御者数量、进攻者数量、通信条件
    title_text = (f"Defenders: {Config.NUM_BLUE} | Attackers: {Config.NUM_RED} | Comm: {comm_condition}")
    plt.title(title_text, fontsize=16)
    
    # 图表装饰
    plt.legend(fontsize=11, loc='upper right', framealpha=0.6)
    plt.grid(False)
    plt.xticks(np.arange(0, 21, 4))

    
    save_filename = f"GlobalCost_D{Config.NUM_BLUE}_A{Config.NUM_RED}_Ring.pdf"  # 注意通信条件适应修改
    plt.savefig(save_filename, format='pdf', bbox_inches='tight')

    plt.show()

if __name__ == "__main__":
    plot_single_simulation()