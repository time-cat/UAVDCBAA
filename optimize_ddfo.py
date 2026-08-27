import optuna
import subprocess
import pickle
import json
import os
import numpy as np

# 仿真参数
SIMULATE_SCRIPT = "simulate.py"
DATA_FILE = "simulation_data.pkl"
EVALS_PER_TRIAL = 4 # 考虑到随机性，每组参数运行多少次取平均

def evaluate_simulation(params, trial_id, eval_idx):
    """
    运行单次仿真并返回评分 (越小越好)
    """
    env = os.environ.copy()
    env["DDFO_OPT_PARAMS"] = json.dumps(params)
    
    # 为了防止并行读写同一个 pkl 文件冲突，给每次评估设置独立的数据保存路径
    temp_data_file = f"sim_data_trial_{trial_id}_{eval_idx}.pkl"
    # 这里我们通过一点 trick 把保存路径传给 simulate.py，
    # 最简单的做法是将 SimConfig.SAVE_PATH 设为一个环境变量。
    # (如果不想改 simulate.py，这里要注意不要多进程并行运行)
    env["SIM_SAVE_PATH"] = temp_data_file
    
    try:
        # 运行仿真脚本（抑制标准输出以保持控制台干净）
        subprocess.run(
            ["python", SIMULATE_SCRIPT],
            env=env,
            stdout=subprocess.DEVNULL, # 不打印仿真过程的print
            stderr=subprocess.PIPE,
            check=True,
            timeout=1600  # 设置超时，防止死循环 (这里设为300秒)
        )
    except subprocess.TimeoutExpired:
        print(f"Trial {trial_id} eval {eval_idx} timed out!")
        return 99999.0 # 超时给予极高惩罚
    except subprocess.CalledProcessError as e:
        print(f"Trial {trial_id} eval {eval_idx} failed: {e.stderr.decode()}")
        return 99999.0

    # 解析结果
    with open(temp_data_file, 'rb') as f:
        log_data = pickle.load(f)
    os.remove(temp_data_file) # 阅后即焚，节省硬盘空间

    # ================= 适应度评分 (Cost Function) 设计 =================
    cost = 0.0   # 目标：Cost越低越好
    for event in log_data['events']:
        if event['type'] == 'TARGET_DESTROYED':
            cost += 800.0  # 核心惩罚：每个突防敌机罚 800
        elif event['type'] == 'INTERCEPTION': # 奖励：拦截点距离地面站越远越好
            intercept_pos, gs_pos = np.array(event['pos']), np.array([0, 0, 120])
            dist_to_gs = np.linalg.norm(intercept_pos - gs_pos)
            # 基础拦截奖励 -150，加上距离奖励 (比如在2000米处拦截，再减去 20)
            cost -= 200.0
            cost -= (dist_to_gs / 100.0)

    return cost

def objective(trial):
    """
    Optuna 的目标函数
    """
    # 1. 定义超参数搜索空间 (根据你的经验设置合理的上下界)
    # params = {
    #     "lambda_a1": trial.suggest_float("lambda_a1", 0.1, 5.0),
    #     "lambda_a2": trial.suggest_float("lambda_a2", 0.1, 5.0),
    #     "lambda_b1": trial.suggest_float("lambda_b1", 0.1, 5.0),
    #     "lambda_b2": trial.suggest_float("lambda_b2", 0.1, 5.0),
    #     "lambda_lf": trial.suggest_float("lambda_lf", 0.5, 5.0),
    #     "epsilon":   trial.suggest_float("epsilon", 0.1, 3.0),
    #     "gamma":     trial.suggest_float("gamma", 0.5, 5.0),
    #     "by_k":      trial.suggest_float("by_k", -5.0, -0.1),
    #     "by_b":      trial.suggest_float("by_b", 5.0, 30.0),
    #     "c_decay":   trial.suggest_float("c_decay", 0.1, 3.0),
    #     "d_decay":   trial.suggest_float("d_decay", 0.1, 3.0),
    # }
    params = {
        "lambda_a1": trial.suggest_float("lambda_a1", 1.0, 6.0),
        "lambda_a2": trial.suggest_float("lambda_a2", 0.0, 0.0),
        "lambda_b1": trial.suggest_float("lambda_b1", 0.0, 0.0),
        "lambda_b2": trial.suggest_float("lambda_b2", 0.0, 0.0),
        "lambda_lf": trial.suggest_float("lambda_lf", 1.0, 20.0),
        "epsilon":   trial.suggest_float("epsilon", 1.0, 1.0),
        "gamma":     trial.suggest_float("gamma", 0.1, 0.1),
        "by_k":      trial.suggest_float("by_k", -5.0, -0.2),
        "by_b":      trial.suggest_float("by_b", 7.0, 37.0),
        "c_decay":   trial.suggest_float("c_decay", 0.0, 0.0),
        "d_decay":   trial.suggest_float("d_decay", 0.0, 0.0),
    }
    
    # 2. 进行多次评估取平均
    total_cost = 0.0
    for i in range(EVALS_PER_TRIAL):
        cost = evaluate_simulation(params, trial.number, i)
        total_cost += cost
        
    avg_cost = total_cost / EVALS_PER_TRIAL
    return avg_cost

if __name__ == "__main__":
    # 创建一个 Optuna 数据库来保存进度（支持中断后继续跑）
    study_name = "ddfo_optimization"
    storage_name = "sqlite:///ddfo_opt.db"
    
    study = optuna.create_study(
        study_name=study_name, 
        storage=storage_name, 
        load_if_exists=True,
        direction="minimize" # 我们的目标是 Cost 最小化
    )
    
    print(f"开始优化，当前已有 {len(study.trials)} 个实验记录。")
    print("可以使用命令 `optuna-dashboard sqlite:///ddfo_opt.db` 在网页端监控优化过程。")
    
    # 开始寻优，设置最大试验次数n_trials（例如跑 200 组参数，大概4小时）
    # n_jobs=1 表示单进程。如果你电脑有10核且内存充足，设为 n_jobs=4 可以同时跑4个仿真！
    study.optimize(objective, n_trials=1000, n_jobs=8)
    
    # 打印最优结果
    print("\n==================================")
    print("优化完成！")
    print(f"最佳 Cost: {study.best_value}")
    print("最佳参数:")
    for key, value in study.best_params.items():
        print(f"    '{key}': {value:.4f},")
    print("==================================")