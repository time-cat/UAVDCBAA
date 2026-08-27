import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'decider'))

import numpy as np
import matplotlib.pyplot as plt
from decider.decider_test import Config, InterceptionEnv, run_distributed_simulation

def plot_local_convergence():
    env = InterceptionEnv()
    
    # 通信条件设置
    comm_condition = "Ring Topology"
    adj_matrix = np.zeros((Config.NUM_BLUE, Config.NUM_BLUE))
    for i in range(Config.NUM_BLUE):
        adj_matrix[i, (i - 1) % Config.NUM_BLUE] = 1
        adj_matrix[i, (i + 1) % Config.NUM_BLUE] = 1
    
    # 运行并获取所有数据
    _, _, history_data = run_distributed_simulation(env, adj_matrix, INERTIA=0.0)
    
    agents_true_costs = history_data['agents_true_costs']
    agents_local_costs = history_data['agents_local_costs'] # 如果你想画这个，随时可以替换

    # 绘制图片
    plt.figure(figsize=(10, 6))
    
    # 绘制每个智能体的真实局部代价曲线 (为了避免线条太乱，可以设置 alpha 透明度)
    for i in range(Config.NUM_BLUE):
        plt.plot(agents_true_costs[i], alpha=0.5, linewidth=1.5)
        
    title_text = (f"Local True Costs Convergence\n"
                  f"Defenders: {Config.NUM_BLUE} | Attackers: {Config.NUM_RED} | Comm: {comm_condition}")
    plt.title(title_text, fontsize=15, fontweight='bold', pad=15)
    plt.xlabel('Iteration Step', fontsize=12)
    plt.ylabel('Local True Objective Value', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_local_convergence()