import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

# 设置字体以支持图表中的中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False 

def generate_reward_matrix(n, m, seed=None):
    if seed is not None:
        np.random.seed(seed)
    return np.random.randint(1, 100, size=(n, m))

# --- 算法 1: CBAA ---
def run_cbaa(C, iterations=200):
    num_agents, num_tasks = C.shape
    y = np.zeros((num_agents, num_tasks))
    z = np.full((num_agents, num_tasks), -1, dtype=int)
    x = np.full(num_agents, -1, dtype=int)
    history =[]

    for t in range(iterations):
        for i in range(num_agents):
            if x[i] != -1 and z[i, x[i]] != i:
                x[i] = -1
            if x[i] == -1:
                valid_mask = C[i, :] > y[i, :]
                if np.any(valid_mask):
                    best_task = np.where(valid_mask)[0][np.argmax(C[i, valid_mask])]
                    x[i] = best_task
                    y[i, best_task] = C[i, best_task]
                    z[i, best_task] = i

        for j in range(num_tasks):
            max_val = np.max(y[:, j])
            potential_winners = np.where(y[:, j] == max_val)[0]
            actual_winner = np.min(z[potential_winners, j]) if max_val > 0 else -1
            y[:, j] = max_val
            z[:, j] = actual_winner
            
        current_reward = sum(C[i, x[i]] for i in range(num_agents) if x[i] != -1)
        history.append(current_reward)

    return x, current_reward, history

# --- 算法 2: 原始 Dual Decomposition ---
def run_dual_decomposition(C, iterations=200, step_size=0.5):
    num_agents, num_tasks = C.shape
    prices = np.zeros(num_tasks)
    history =[]
    
    for t in range(iterations):
        x_decisions = np.zeros((num_agents, num_tasks))
        for i in range(num_agents):
            profits = C[i, :] - prices
            if np.max(profits) > 0:
                x_decisions[i, np.argmax(profits)] = 1
        
        demand = np.sum(x_decisions, axis=0)
        prices = np.maximum(0, prices + step_size * (demand - 1))

        final_assignment = np.full(num_agents, -1, dtype=int)
        all_potential =[]
        for i in range(num_agents):
            for j in range(num_tasks):
                all_potential.append((C[i, j] - prices[j], i, j))
        
        all_potential.sort(key=lambda x: x[0], reverse=True)
        assigned_agents = set()
        assigned_tasks = set()
        for _, i, j in all_potential:
            if i not in assigned_agents and j not in assigned_tasks:
                final_assignment[i] = j
                assigned_agents.add(i)
                assigned_tasks.add(j)

        current_reward = sum(C[i, final_assignment[i]] for i in range(num_agents) if final_assignment[i] != -1)
        history.append(current_reward)

    return final_assignment, current_reward, history

# --- 算法 3: 改进后的 Dual Decomposition (Softmax / 熵正则化) ---
def run_improved_dual_decomposition(C, iterations=200):
    num_agents, num_tasks = C.shape
    prices = np.zeros(num_tasks)
    history = []
    
    # --- 超参数设置 ---
    initial_step = 2.0
    initial_tau = 10.0
    min_tau = 0.05
    deadzone = 0.02  # 如果需求偏离 1.0 的程度小于 2%，则不更新价格
    
    last_assignment = np.full(num_agents, -1, dtype=int)
    stable_count = 0  # 计数器：用于检测解是否已经稳定

    for t in range(iterations):
        # 1. 动态衰减温度和步长
        tau = max(min_tau, initial_tau * (0.9 ** t))
        current_step = initial_step / (1 + 0.1 * t)
        
        # 2. 计算 Softmax 期望需求 (同上)
        profits = C - prices
        max_profits = np.max(profits, axis=1, keepdims=True)
        exp_profits = np.exp((profits - max_profits) / tau)
        exp_dummy = np.exp((0 - max_profits) / tau)
        prob_matrix = exp_profits / (np.sum(exp_profits, axis=1, keepdims=True) + exp_dummy)
        
        expected_demand = np.sum(prob_matrix, axis=0)
        
        # 3. 核心改进：带死区的梯度更新
        gradient = expected_demand - 1
        
        # 逻辑：如果梯度很小，说明已经达到了“动态平衡”，强制不移动价格
        # 这样可以消除 Softmax 带来的微小残留震荡
        effective_gradient = np.where(np.abs(gradient) < deadzone, 0, gradient)
        
        # 更新价格
        prices = np.maximum(0, prices + current_step * effective_gradient)

        # 4. 启发式投影获取当前可行解
        final_assignment = np.full(num_agents, -1, dtype=int)
        all_potential = []
        for i in range(num_agents):
            for j in range(num_tasks):
                all_potential.append((C[i, j] - prices[j], i, j))
        
        all_potential.sort(key=lambda x: x[0], reverse=True)
        assigned_agents, assigned_tasks = set(), set()
        for _, i, j in all_potential:
            if i not in assigned_agents and j not in assigned_tasks:
                final_assignment[i] = j
                assigned_agents.add(i); assigned_tasks.add(j)

        current_reward = sum(C[i, final_assignment[i]] for i in range(num_agents) if final_assignment[i] != -1)
        history.append(current_reward)
        
        # 5. 锁定机制：如果分配方案连续 15 轮不变，我们认为已经收敛，手动锁定价格
        if np.array_equal(final_assignment, last_assignment):
            stable_count += 1
        else:
            stable_count = 0
            last_assignment = final_assignment.copy()
            
        if stable_count > 15:
            # 已经稳定，后续 history 直接填充当前收益并跳出循环
            remaining = iterations - 1 - t
            history.extend([current_reward] * remaining)
            break

    return final_assignment, current_reward, history

def run_auction_algorithm(C, eps=None, iterations=500):
    """
    分布式竞拍算法 (Auction Algorithm)
    C: 收益矩阵 (n x m)
    eps: 最小加价增量。如果 eps < 1/n，结果一定是全局最优。
    """
    num_agents, num_tasks = C.shape
    if eps is None:
        eps = 1.0 / (num_agents + 1) # 保证最优性的理论阈值
    
    # 初始状态
    prices = np.zeros(num_tasks)      # 任务的市场价格
    agent_to_task = np.full(num_agents, -1, dtype=int) # 智能体分配到的任务
    task_to_agent = np.full(num_tasks, -1, dtype=int)  # 任务归属于哪个智能体
    
    history = []

    for t in range(iterations):
        # 找出所有当前没被分配任务的智能体
        unassigned_agents = np.where(agent_to_task == -1)[0]
        
        if len(unassigned_agents) == 0:
            # 所有人都分到了任务，提前退出
            # 为了画图对齐，补充后续的 history
            history.extend([history[-1]] * (iterations - t))
            break

        # --- 竞价阶段 (Bidding Phase) ---
        # 存储本轮所有未分配智能体的出价信息
        bids = [] # 格式: (agent_idx, task_idx, bid_value)

        for i in unassigned_agents:
            # 计算当前每个任务对该智能体的价值: 收益 - 价格
            values = C[i, :] - prices
            
            # 找到价值最大的前两个任务
            idx = np.argsort(values)
            j_best = idx[-1]      # 最好的任务
            j_second = idx[-2]    # 次好的任务
            
            v_best = values[j_best]
            v_second = values[j_second]
            
            # 计算出价: 
            # 价格 = 当前价格 + (第一名和第二名的价值差) + eps
            # 这种出价策略保证了出价人至少比其他人多付一点，且能打破平衡
            bid_increment = v_best - v_second + eps
            new_bid = prices[j_best] + bid_increment
            
            bids.append((i, j_best, new_bid))

        # --- 竞争阶段 (Assignment Phase) ---
        # 任务只接受出价最高的那个人
        for i, j, bid_val in bids:
            if bid_val > prices[j]:
                # 1. 之前的赢家变回未分配状态
                old_agent = task_to_agent[j]
                if old_agent != -1:
                    agent_to_task[old_agent] = -1
                
                # 2. 更新任务的价格和赢家
                prices[j] = bid_val
                task_to_agent[j] = i
                agent_to_task[i] = j

        # 记录当前的总收益
        current_reward = sum(C[i, agent_to_task[i]] for i in range(num_agents) if agent_to_task[i] != -1)
        history.append(current_reward)

    return agent_to_task, current_reward, history

# ==================== 运行与测试部分 ====================
N, M = 30, 30
# 固定随机种子，保证每次生成的图表一致，方便观察
# C_test = generate_reward_matrix(N, M, seed=46)
C_test = generate_reward_matrix(N, M)

row_ind, col_ind = linear_sum_assignment(C_test, maximize=True)
optimal_score = C_test[row_ind, col_ind].sum()

iterations = 100
_, score_cbaa, history_cbaa = run_cbaa(C_test, iterations=iterations)
_, score_dual, history_dual = run_dual_decomposition(C_test, iterations=iterations, step_size=0.5)
_, score_imp_dual, history_imp_dual = run_improved_dual_decomposition(C_test, iterations=iterations)
_, score_auc, history_auc = run_auction_algorithm(C_test, iterations=iterations)

# ==================== 绘图与标注部分 ====================
plt.figure(figsize=(14, 7))

# 1. 原始对偶优化 (设置一定的透明度以防遮挡其他曲线)
plt.plot(history_dual, label='原始对偶优化 (剧烈震荡)', color='orange', alpha=0.5, linewidth=1.5)

# 2. 改进后的对偶优化
plt.plot(history_imp_dual, label='改进对偶优化 (动量+衰减)', color='green', linewidth=2.5)

# 3. CBAA 算法
plt.plot(history_cbaa, label='CBAA 算法 (稳步上升)', color='blue', linewidth=2.5, linestyle='-.')

# 4. Auction
plt.plot(history_auc, label='分布式竞拍算法 (Auction)', color='purple', linewidth=2)

# 5. 全局最优线
plt.axhline(y=optimal_score, color='red', linestyle='--', linewidth=2, label=f'全局最优 ({optimal_score})')

# 智能标注：在第 200 轮的终点位置标出各自的最终收益
plt.annotate(f'CBAA 最终:{history_cbaa[-1]}', 
             (iterations-1, history_cbaa[-1]), textcoords="offset points", xytext=(-40, -15), ha='center', fontsize=11, color='blue', weight='bold')

plt.annotate(f'改进对偶 最终:{history_imp_dual[-1]}', 
             (iterations-1, history_imp_dual[-1]), textcoords="offset points", xytext=(-40, 10), ha='center', fontsize=11, color='green', weight='bold')

plt.annotate(f'原始对偶 最终:{history_dual[-1]}', 
             (iterations-1, history_dual[-1]), textcoords="offset points", xytext=(-40, -35), ha='center', fontsize=11, color='darkorange')

plt.title('三种分配算法的全局收益变化对比 (N=25, M=25)', fontsize=14)
plt.xlabel('迭代次数 (Communication Rounds)', fontsize=12)
plt.ylabel('系统总收益 (Total Reward)', fontsize=12)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.7)

plt.tight_layout()
plt.show()