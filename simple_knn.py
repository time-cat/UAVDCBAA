import numpy as np
import pickle
from sklearn.neighbors import KNeighborsRegressor # 假设是回归输出概率

def create_lookup_table():
    with open("intercept_model.pkl", "rb") as f:
        knn_model = pickle.load(f)
        
    # 定义网格范围（假设距离最大 10000米，如果更大自行修改）
    d_js_grid = np.linspace(0, 10000, 50)  
    d_ij_grid = np.linspace(0, 10000, 50)
    angle_grid = np.linspace(0, np.pi, 20)
    
    # 构建包含 50x50x20 = 50000 个点的坐标系
    D_JS, D_IJ, ANGLE = np.meshgrid(d_js_grid, d_ij_grid, angle_grid, indexing='ij')
    points = np.c_[D_JS.ravel(), D_IJ.ravel(), ANGLE.ravel()]
    
    # 批量生成所有的概率结果 (这里等一小会)
    probs = knn_model.predict(points).reshape(len(d_js_grid), len(d_ij_grid), len(angle_grid))
    
    # 存盘
    with open("intercept_lookup.pkl", "wb") as f:
        pickle.dump((d_js_grid, d_ij_grid, angle_grid, probs), f)

create_lookup_table()