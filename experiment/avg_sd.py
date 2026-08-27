import numpy as np

# 1. 输入数据
other_mission_time = 27.9221
decision_times = np.array([0.36, 0.26, 0.28, 0.36, 0.45, 0.24, 0.20, 0.28, 0.26, 0.48,
                           0.24, 0.20, 0.33, 0.36, 0.35, 0.24, 0.20, 0.33, 0.36, 0.28,
                           0.36, 0.37, 0.27, 0.29, 0.29, 0.47, 0.25, 0.38, 0.21, 0.24,
                           0.39, 0.29, 0.47, 0.25, 0.49, 0.26, 0.38, 0.18, 0.37, 0.36,
                           0.39, 0.29, 0.22, 0.26, 0.20, 0.19, 0.28, 0.38, 0.26, 0.29])  # 决策时间向量

print(np.mean(decision_times))
# 2. 计算占比 (%)
# 公式：(单次决策时间 / 总时间) * 100
percentages = (decision_times / ( other_mission_time + np.mean(decision_times) )) * 100

# 3. 计算占比的平均值 (Mean)
mean_percentage = np.mean(percentages)

# 4. 计算占比的标准差 (Standard Deviation)
# 在学术论文中，通常使用样本标准差，所以设置 ddof=1
std_percentage = np.std(percentages, ddof=1)

# 5. 打印结果
print("--- 计算结果 ---")
print(f"各项占比 (%): {np.round(percentages, 4)}")
print(f"平均占比 (Mean): {mean_percentage:.4f} %")
print(f"标准差 (SD): {std_percentage:.4f} %")

print("\n--- LaTeX 表格填写建议 ---")
# 保留两位小数通常符合 IEEE 标准
print(f"{mean_percentage:.2f} $\\pm$ {std_percentage:.2f}")