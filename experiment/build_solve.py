import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 场景生成与问题实例定义
# ==========================================
def generate_scenario(num_defenders, num_attackers, seed=42):
    np.random.seed(seed)
    area_size = 3.0  # 3km x 3km
    pos_s = np.array([area_size / 2, area_size / 2])
    pos_d = np.random.uniform(0, area_size, size=(num_defenders, 2))
    pos_a = np.random.uniform(0, area_size, size=(num_attackers, 2))
    return pos_d, pos_a, pos_s

# ==========================================
# 基于注水法的 V_i 子问题快速求解器
# ==========================================
def solve_subproblem_V_i(residual_flow, C_i, gamma):
    """
    使用注水法求解 V_i 子问题:
    min <C_i, N_i> + (gamma/2) * ||N_i||^2, s.t. sum(N_i) = residual_flow, 0 <= N_i <= 1
    """
    num_targets = len(C_i)
    residual_flow = np.clip(residual_flow, 0.0, num_targets)
    
    if residual_flow == 0.0:
        return 0.0, np.zeros(num_targets)
    elif residual_flow == num_targets:
        N_opt = np.ones(num_targets)
        return np.dot(C_i, N_opt) + (gamma / 2.0) * np.sum(N_opt**2), N_opt

    # 二分查找拉格朗日乘子 (水位)
    lambda_low = np.min(C_i)
    lambda_high = np.max(C_i) + gamma
    
    for _ in range(60):
        lambda_mid = (lambda_low + lambda_high) / 2.0
        N_mid = np.clip((lambda_mid - C_i) / gamma, 0.0, 1.0)
        if np.sum(N_mid) < residual_flow:
            lambda_low = lambda_mid
        else:
            lambda_high = lambda_mid
            
    lambda_opt = (lambda_low + lambda_high) / 2.0
    N_opt = np.clip((lambda_opt - C_i) / gamma, 0.0, 1.0)
    
    obj_val = np.dot(C_i, N_opt) + (gamma / 2.0) * np.sum(N_opt**2)
    return obj_val, N_opt


# 【升级版】基于迭代最佳响应 (Iterative Best Response) 的求解器
# 彻底解决单次贪婪带来的震荡和蝴蝶效应，模拟分布式博弈共识
def build_and_solve_assignment(
    pos_d, pos_a, pos_s, step_idx=0, prev_assignment=None,
    lambda1=1.5, lambda2=0.8, lambda3=1.0, lambda4=0.3, gamma=2.0, alpha=40.0, beta=1.5
):
    N = len(pos_d)
    M = len(pos_a)

    rho = N / M
    
    # 1. 预计算 C 矩阵和 B_orig 矩阵 (保持不变)
    C_matrix = np.zeros((M, M))
    for j in range(M):
        for k in range(M):
            if j == k:
                C_matrix[j, k] = 999999 
            else:
                dist_jk = np.linalg.norm(pos_a[j] - pos_a[k])
                dist_ks = np.linalg.norm(pos_a[k] - pos_s)
                C_matrix[j, k] = lambda3 * dist_jk - lambda4 / (dist_ks + 1.0)

    B_orig = np.zeros((N, M))
    for i in range(N):
        for j in range(M):
            dist_ij = np.linalg.norm(pos_d[i] - pos_a[j])
            dist_js = np.linalg.norm(pos_a[j] - pos_s)
            B_orig[i, j] = lambda1 * dist_ij - lambda2 / (dist_js + 1.0)
            
    h_val = 0.1

    # ==========================================
    # 2. 【核心修改】初始化分配逻辑
    # ==========================================
    current_choices = np.zeros(N, dtype=int)
    K = np.zeros(M)

    if prev_assignment is not None:
        current_choices = np.argmax(prev_assignment, axis=1)
        # 统计每个敌机被分配了多少人
        for j_choice in current_choices:
            K[j_choice] += 1
        if step_idx > 0:
            print(f"[Solver] Step {step_idx}: 继承上一时刻分配作为博弈起点")
    else:
        for i in range(N):
            best_j = np.argmin(B_orig[i, :])
            current_choices[i] = best_j
            K[best_j] += 1
        print(f"[Solver] Step {step_idx}: 初始步，执行贪婪初始化")
        
    B_shaped = np.zeros((N, M))

    # --- 【新增打印】打印核心矩阵 ---
    print(f"\n[{'='*15} Step {step_idx} 分配阶段数据打印 {'='*15}]")
    print("1. 转移代价矩阵 C_matrix (展示所有目标之间的转移代价):")
    print(np.round(C_matrix[:, :], 2))
    
    print("\n2. 初始分配代价 B_orig (全部我方 vs 全部敌方):")
    print(np.round(B_orig[:, :], 2))

    # ==========================================
    # 3. 核心修复：引入多次博弈迭代 (Iterative Consensus)
    # ==========================================
    max_iterations = 1
    for iteration in range(max_iterations):
        has_changed = False
        
        for i in range(N):
            # i 准备重新决策，先把自己从大盘子里拿出来
            old_choice = current_choices[i]
            K[old_choice] -= 1
            
            shaped_row = np.zeros(M)
            for j in range(M):
                # 假设 i 选了 j，看看总共有多少人
                n_j = K[j] + 1
                load_factor = n_j / rho
                # --- 计算 n=1 时的基础隔离流 ---
                base_p_j = 1 - (1 - h_val)**1
                base_s_ij = base_p_j / 1
                base_residual_flow = 1.0 - base_s_ij
                # --- 计算当前 n_j 下的真实剩余流 ---
                p_j = 1 - (1 - h_val)**n_j
                s_ij = p_j / n_j
                residual_flow = 1.0 - s_ij
                
                valid_indices =[k for k in range(M) if k != j]
                C_j = C_matrix[j, valid_indices]
                
                # 分别计算当前 V_i 和 基础 V_i_base
                V_i, _ = solve_subproblem_V_i(residual_flow, C_j, gamma)
                V_i_base, _ = solve_subproblem_V_i(base_residual_flow, C_j, gamma)

                shaped_row[j] = B_orig[i, j] + alpha * (load_factor**2) * (V_i - V_i_base) + beta * V_i_base
                
            B_shaped[i, :] = shaped_row
            
            # i 做出新的最佳选择
            new_choice = np.argmin(shaped_row)
            
            # 把自己放回大盘子
            K[new_choice] += 1
            current_choices[i] = new_choice
            
            if new_choice != old_choice:
                has_changed = True
                
        # 如果所有人在这轮里都没有改变主意，说明达成了纳什均衡，提前结束！
        if not has_changed:
            if step_idx == 0:
                print(f"[Solver] Step {step_idx}: 经过 {iteration + 1} 轮博弈，达成纳什均衡！")
            break

    print(f"\n4. 本轮最终各敌机被分配攻击的人数 K 向量: {K}")
    print("=" * 55)
    # 4. 生成最终输出矩阵
    M_assign = np.zeros((N, M), dtype=int)
    for i in range(N):
        M_assign[i, current_choices[i]] = 1
        
    return M_assign, B_orig, B_shaped

def build_and_solve_assignment_1(
    pos_d, pos_a, pos_s, step_idx=0, prev_assignment=None,
    lambda1=2.0, lambda2=1.0, lambda3=1.0, lambda4=0.3, gamma=2.0, alpha=2.0
):
    N = len(pos_d)
    M = len(pos_a)
    
    C_matrix = np.zeros((M, M))
    for j in range(M):
        for k in range(M):
            if j == k:
                C_matrix[j, k] = 999999 # 不可能转移到自身
            else:
                dist_jk = np.linalg.norm(pos_a[j] - pos_a[k])
                dist_ks = np.linalg.norm(pos_a[k] - pos_s)
                C_matrix[j, k] = lambda3 * dist_jk + lambda4 * dist_ks

    B_orig = np.zeros((N, M))
    for i in range(N):
        for j in range(M):
            dist_ij = np.linalg.norm(pos_d[i] - pos_a[j])
            dist_js = np.linalg.norm(pos_a[j] - pos_s)
            B_orig[i, j] = lambda1 * dist_ij - lambda2 / (dist_js + 1.0)
    h_val = 0.6 # 假设单架无人机的成功拦截概率为 0.6

    B_shaped = np.zeros((N, M))
    K = np.zeros(M)

    # --- 【新增打印】打印核心矩阵 ---
    print(f"\n[{'='*15} Step {step_idx} 分配阶段数据打印 {'='*15}]")
    print("1. 转移代价矩阵 C_matrix (展示所有目标之间的转移代价):")
    print(np.round(C_matrix[:, :], 2))
    
    print("\n2. 初始分配代价 B_orig (全部我方 vs 全部敌方):")
    print(np.round(B_orig[:, :], 2))

    for i in range(N):     
        # 2. 近似求解：贪婪引入边际 V_i 代价
        shaped_row = np.zeros(M)
        V_i_list = np.zeros(M) # 用于记录打印 V_i
        for j in range(M):
            # 假设无人机 i 选择了敌机 j，计算总人数
            n_j = K[j] + 1
            
            # 计算总摧毁率 p_j, 个人消耗率 s_ij, 和存活剩余流
            p_j = 1 - (1 - h_val)**n_j
            s_ij = p_j / n_j
            residual_flow = 1.0 - s_ij
            
            # 提取敌机 j 到其他敌机 k 的转移代价向量
            valid_indices = [k for k in range(M) if k != j]
            C_j = C_matrix[j, valid_indices]
            
            # 求解次级分配代价 V_i
            V_i, _ = solve_subproblem_V_i(residual_flow, C_j, gamma)
            V_i_list[j] = V_i
            # 【核心修改】原本是 + alpha * K，现在替换成了严谨的推导项 + V_i
            shaped_row[j] = B_orig[i, j] + alpha * V_i
            
        B_shaped[i, :] = shaped_row
        j_star = np.argmin(shaped_row)
        K[j_star] += 1

        # --- 【新增打印】跟踪我方无人机 D0 的详细决策过程 ---
        print(f"\n3. 追踪我方无人机 {i} 的决策数据:")
        print(f"   -> 面对各敌机的 V_i 惩罚项: {np.round(V_i_list, 3)}")
        print(f"   -> 最终综合代价 (B_orig + 5*V_i): {np.round(shaped_row, 3)}")
        print(f"   -> 最终选择敌机: A{j_star}")

    print(f"\n4. 本轮最终各敌机被分配攻击的人数 K 向量: {K}")
    print("=" * 55)

    M_assign = np.zeros((N, M), dtype=int)
    for i in range(N):
        j_star = np.argmin(B_shaped[i, :])
        M_assign[i, j_star] = 1
        
    return M_assign, B_orig, B_shaped

# ==========================================
# 2. 算法求解 (集中式求解器 + 代价塑形)
# ==========================================
# def build_and_solve_assignment(pos_d, pos_a, pos_s, step_idx=0, lambda1=1.0, lambda2=1.0, alpha=15.0):
#     N = len(pos_d)
#     M = len(pos_a)
    
#     B_orig = np.zeros((N, M))
#     B_shaped = np.zeros((N, M))
#     K = np.zeros(M)
    
#     for i in range(N):
#         for j in range(M):
#             dist_ij = np.linalg.norm(pos_d[i] - pos_a[j])
#             dist_js = np.linalg.norm(pos_a[j] - pos_s)
#             epsilon = 1.0
#             B_orig[i, j] = lambda1 * dist_ij - lambda2 / (dist_js + epsilon)
        
#         # 【修复】将原来的 0 * K 改为 alpha * K，使得拥挤惩罚生效
#         shaped_row = B_orig[i, :] + alpha * K
#         B_shaped[i, :] = shaped_row
        
#         j_star = np.argmin(shaped_row)
#         K[j_star] += 1

#     M_assign = np.zeros((N, M), dtype=int)
#     for i in range(N):
#         j_star = np.argmin(B_shaped[i, :])
#         M_assign[i, j_star] = 1
        
#     return M_assign, B_orig, B_shaped

# ==========================================
# 3. 动态更新逻辑 (单步变化函数)
# ==========================================
def update_positions(pos_d, pos_a, pos_s, M_assign, step_size_d=0.1, step_size_a=0.1):
    """
    更新我方与敌方无人机的坐标（单步长）
    :param step_size: 移动步长（代表一致的速度）
    """
    N = len(pos_d)
    M = len(pos_a)
    
    new_pos_d = np.copy(pos_d)
    new_pos_a = np.copy(pos_a)
    
    # 1. 我方无人机移动：朝向分配的目标敌机
    for i in range(N):
        target_j = np.argmax(M_assign[i, :]) # 找到分配的敌机索引
        target_pos = pos_a[target_j]
        
        vec_d = target_pos - pos_d[i]
        dist_d = np.linalg.norm(vec_d)
        
        if dist_d > step_size_d:
            dir_d = vec_d / dist_d  # 归一化方向向量
            new_pos_d[i] += step_size_d * dir_d
        else:
            new_pos_d[i] = target_pos # 距离极近时直接贴合
            
    # 2. 敌方无人机移动：地面站吸引 + 最近我方排斥
    for j in range(M):
        # A. 计算指向地面站的吸引力向量
        vec_attract = pos_s - pos_a[j]
        dist_attract = np.linalg.norm(vec_attract)
        dir_attract = vec_attract / (dist_attract + 1e-5) # 归一化方向
        mag_attract = 1.0 / (dist_attract + 0.1) # 越近吸引越大 (加0.1防除零)
        
        # B. 计算背离最近我方的排斥力向量
        dists_to_defenders = np.linalg.norm(pos_d - pos_a[j], axis=1)
        closest_d_idx = np.argmin(dists_to_defenders) # 找到最近的我方
        dist_repel = dists_to_defenders[closest_d_idx]
        
        vec_repel = pos_a[j] - pos_d[closest_d_idx] # 方向为 我方 -> 敌方 (即背离)
        dir_repel = vec_repel / (dist_repel + 1e-5) # 归一化方向
        mag_repel = 1.0 / (dist_repel + 0.1) # 越近排斥越大
        
        # C. 形成和向量
        vec_total = (mag_attract * dir_attract) + (mag_repel * dir_repel)
        norm_total = np.linalg.norm(vec_total)
        
        if norm_total > 1e-5:
            dir_total = vec_total / norm_total # 归一化和向量以保证速度(步长)一致
            new_pos_a[j] += step_size_a * dir_total

    return new_pos_d, new_pos_a

# ==========================================
# 4. 结果可视化
# ==========================================
def plot_assignment(pos_d, pos_a, pos_s, M_assign, step_idx=0):
    plt.figure(figsize=(7, 6))
    
    # 绘制地面站
    plt.scatter(pos_s[0], pos_s[1], c='black', marker='*', s=300, label='Ground Station ($p_s$)')
    
    # 绘制敌方无人机
    plt.scatter(pos_a[:, 0], pos_a[:, 1], c='red', marker='v', s=100, label='Attacker UAVs ($V_a$)')
    for j, pos in enumerate(pos_a):
        plt.text(pos[0]+0.05, pos[1]+0.05, f'A{j}', color='red', fontsize=12, fontweight='bold')
        
    # 绘制我方无人机
    plt.scatter(pos_d[:, 0], pos_d[:, 1], c='blue', marker='o', s=100, label='Defender UAVs ($V_d$)')
    for i, pos in enumerate(pos_d):
        plt.text(pos[0]-0.12, pos[1]+0.05, f'D{i}', color='blue', fontsize=10)
        
    # 绘制分配连线
    N, M = M_assign.shape
    for i in range(N):
        for j in range(M):
            if M_assign[i, j] == 1:
                plt.plot([pos_d[i, 0], pos_a[j, 0]], [pos_d[i, 1], pos_a[j, 1]], 'k--', alpha=0.5)
                dx = pos_a[j, 0] - pos_d[i, 0]
                dy = pos_a[j, 1] - pos_d[i, 1]
                plt.arrow(pos_d[i, 0], pos_d[i, 1], dx*0.9, dy*0.9, 
                          head_width=0.06, head_length=0.08, fc='gray', ec='gray', alpha=0.6)

    coverage = np.sum(M_assign, axis=0)
    plt.title(f"Step {step_idx}: Swarm Interception (Coverage: {np.sum(coverage > 0)}/{M})", fontsize=14)
    plt.xlabel("X Coordinate (km)")
    plt.ylabel("Y Coordinate (km)")
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.xlim(0, 3)
    plt.ylim(0, 3)
    plt.legend(loc='upper right')
    plt.tight_layout()
    # 使用 block=False 可以让多张图在最后同时呈现而不会阻塞代码
    plt.show(block=False)

# ==========================================
# 5. 主函数运行
# ==========================================
if __name__ == "__main__":
    num_defenders = 4
    num_attackers = 3
    total_steps = 3
    seed = 53
    # 1. 初始场景生成
    pos_d, pos_a, pos_s = generate_scenario(num_defenders, num_attackers, seed)
    print("========= 初始坐标 =========")
    print(f"地面站 pos_s: {pos_s}")
    print(f"敌方坐标: {pos_a}")
    print(f"我方坐标: {pos_d}")
    print("===========================\n")

    last_assignment = None
    print("========= 动态拦截仿真开始 =========")
    
    # 执行 Initial state (Step 0) 以及 接下来的 3 个 Step
    for step in range(total_steps + 1):
        # 针对当前位置求解新的分配 (因为敌我都在动，分配策略需要实时更新)
        M_assign, B_orig, B_shaped = build_and_solve_assignment(pos_d, pos_a, pos_s, step_idx=step, prev_assignment=last_assignment)
        last_assignment = M_assign.copy()
        # 画出当前状态的图
        plot_assignment(pos_d, pos_a, pos_s, M_assign, step_idx=step)
        
        if step < total_steps:
            # 执行单步移动更新坐标
            pos_d, pos_a = update_positions(pos_d, pos_a, pos_s, M_assign, step_size_d=0.12, step_size_a=0.1)

    # 保持所有图像显示不被立即关闭
    plt.show()