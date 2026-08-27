import numpy as np
import pickle
import pyvista as pv
import os
import matplotlib.colors as mcolors
from scipy.interpolate import splprep, splev

# ==========================================
# 调试开关
# True: 弹窗交互。用鼠标调整好最帅视角后，按 'q' 键退出，会自动保存该视角的超清大图！
# False: 后台静默渲染（使用代码计算好的默认跟随视角）。
# ==========================================
INTERACTIVE_MODE = True 

# ==========================================
# 1. 基础数学辅助函数
# ==========================================
def get_rotation_matrix(theta, psi, phi):
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    
    R_z = np.array([[c_psi, -s_psi, 0],[s_psi, c_psi, 0], [0, 0, 1]])
    # 注意 R_y 的 sin 正负号反转了 (改变了抬头/低头的正反)
    R_y = np.array([[c_th, 0, -s_th], [0, 1, 0], [s_th, 0, c_th]])
    # 同理也可以反转 R_x 的符号来测试 Roll 滚转是否正确
    R_x = np.array([[1, 0, 0],[0, c_phi, s_phi],[0, -s_phi, c_phi]])
    
    # 基础飞行姿态矩阵
    R_base = R_z @ R_y @ R_x
    
    # ==========================================
    # 绕 Z 轴原地旋转 180 度
    # X 和 Y 取反，Z 保持不变。这能完美将机头机尾对调，且不破坏原本正确的滚转和俯仰动作
    # ==========================================
    R_fix = np.array([[-1,  0,  0],
                      [ 0, -1,  0],[ 0,  0,  1]])
    
    # 先做模型 180 度掉头，再套用飞行姿态
    return R_base @ R_fix

def get_closest_frame(times, t_target):
    if not times: return 0
    if t_target >= times[-1]: return len(times) - 1 
    return min(range(len(times)), key=lambda i: abs(times[i] - t_target))

def draw_uavs_to_plotter(target_plotter, data_source, tracked_uids, color_hex, base_mesh, t_start, t_end, times, Z_SHRINK_RATIO):
    phantom_times = np.arange(t_start, t_end + 1e-3, 0.13)
    for uid in tracked_uids:
        data_list = data_source[uid]
        for pt in phantom_times:
            frame_idx = get_closest_frame(times, pt)
            if frame_idx >= len(data_list): continue
            record = data_list[frame_idx]
            if record['alive']:
                state = record['state']
                pos, theta, psi, phi = state[0:3]*0.001, state[4], state[5], state[6]
                pos[2] *= Z_SHRINK_RATIO
                time_ratio = (pt - t_start) / (t_end - t_start + 1e-5)
                alpha_val = 0.15 + 0.2 * time_ratio
                
                R = get_rotation_matrix(theta, psi, phi)
                transform_matrix = np.eye(4)
                transform_matrix[:3, :3] = R
                transform_matrix[:3, 3] = pos
                
                mesh_copy = base_mesh.copy()
                mesh_copy.transform(transform_matrix, inplace=True)
                target_plotter.add_mesh(mesh_copy, color=color_hex, opacity=alpha_val, 
                                        specular=0.6, ambient=0.3, diffuse=0.8, smooth_shading=True)
                
# ==========================================
# 2. 核心 3D 渲染逻辑
# ==========================================
def render_chase_scene():
    data_file = "simulation_data_4_1.pkl"
    stl_filepath = "plot/plane.stl"
    output_img_path = "model_render.png"

    if not os.path.exists(data_file):
        print(f"Error: {data_file} not found!")
        return

    print("Loading simulation data...")
    with open(data_file, 'rb') as f:
        log_data = pickle.load(f)
        
    times = log_data['time']
    t_max = times[-1] if times else 120.0
    
    # 设定 60s ~ 90s 的高能追逐阶段
    t_end = 75.0
    t_start = 67.7
    Z_SHRINK_RATIO = 0.8
    
    # 初始化 PyVista Plotter (设置高分辨率画布 2000x1000)
    plotter = pv.Plotter(off_screen=not INTERACTIVE_MODE, window_size=(2000, 1000))
    plotter.set_background("white")

    # 开启高级光影效果
    plotter.enable_anti_aliasing('msaa')   # 开启多重采样抗锯齿
    plotter.enable_ssao(radius=0.6)        # 开启屏幕空间环境光遮蔽 (增强立体感)

    # 加载无人机模型
    try:
        base_uav_mesh = pv.read(stl_filepath)
        # 近端视角下将模型稍微放大，压迫感更强
        MODEL_ENLARGE_FACTOR = 0.00006
        base_uav_mesh.scale(MODEL_ENLARGE_FACTOR, inplace=True)
    except Exception as e:
        print(f"Warning: STL loading failed ({e}). Using simple Cone.")
        base_uav_mesh = pv.Cone(direction=(1, 0, 0), radius=0.08, height=0.3)

    # tracked_atts = list(log_data['attackers'].keys())
    # tracked_defs = list(log_data['defenders'].keys())
    tracked_atts = ['attacker_15']
    tracked_defs = ['defender_01']

    # 调试输出：看看选到了哪些
    print(f"Tracking Attackers: {tracked_atts}")
    print(f"Tracking Defenders: {tracked_defs}")

    camera_focus_pts =[]

    def draw_uavs(data_source, tracked_uids, color_hex):
        # 残影时间间隔: 每 0.5 秒一个残影，让动态更连贯
        phantom_times = np.arange(t_start, t_end + 1e-3, 0.13)
        
        for uid in tracked_uids:
            data_list = data_source[uid]
            
            raw_pts =[]
            for idx, d in enumerate(data_list):
                if d['alive'] and t_start <= times[idx] <= t_end:
                    pos = d['state'][0:3] * 0.001
                    pos[2] *= Z_SHRINK_RATIO
                    raw_pts.append(pos)
                    
            if len(raw_pts) < 3: continue
            raw_pts = np.array(raw_pts)

            unique_pts = [raw_pts[0]]
            for pt in raw_pts[1:]:
                if np.linalg.norm(pt - unique_pts[-1]) > 1e-4:
                    unique_pts.append(pt)
            unique_pts = np.array(unique_pts)
                    
            camera_focus_pts.extend(raw_pts)

            # 2. 绘制随时间渐变的无人机模型实体 (Phantom)
            for pt in phantom_times:
                frame_idx = get_closest_frame(times, pt)
                if frame_idx >= len(data_list): continue
                record = data_list[frame_idx]
                if not record['alive']: continue
                
                if abs(times[frame_idx] - pt) < 2.0:
                    state = record['state']
                    pos, theta, psi, phi = state[0:3]*0.001, state[4], state[5], state[6]
                    pos[2] *= Z_SHRINK_RATIO
                    
                    # 渐变透明度
                    time_ratio = (pt - t_start) / (t_end - t_start + 1e-5)
                    alpha_val = 0.15 + 0.2 * time_ratio
                    alpha_val = max(0.15, min(1.0, alpha_val))
                    
                    # 使用 4x4 矩阵应用旋转和平移
                    R = get_rotation_matrix(theta, psi, phi)
                    transform_matrix = np.eye(4)
                    transform_matrix[:3, :3] = R
                    transform_matrix[:3, 3] = pos
                    
                    # 复制基础模型并进行空间变换
                    mesh_copy = base_uav_mesh.copy()
                    mesh_copy.transform(transform_matrix, inplace=True)
                    
                    # 添加到渲染器，赋予金属质感反光 (specular/ambient)
                    plotter.add_mesh(mesh_copy, color=color_hex, opacity=alpha_val, 
                                     specular=0.6, ambient=0.3, diffuse=0.8, 
                                     smooth_shading=True)

    print("Building 3D geometries...")
    draw_uavs(log_data['attackers'], tracked_atts, '#FF3333')  # 红色攻击方
    draw_uavs(log_data['defenders'], tracked_defs, '#3333FF')  # 蓝色防守方

    # 设置默认相机机位 (越肩跟随视角)
    if camera_focus_pts:
        pts = np.array(camera_focus_pts)
        centroid = np.mean(pts, axis=0)
        dir_vec = pts[-1] - pts[0]
        dir_norm = dir_vec / (np.linalg.norm(dir_vec) + 1e-6)
        
        # 默认放在目标群组后方 2.0km，偏上 0.8km 的位置
        cam_pos = centroid - dir_norm * 2.0 + np.array([0, 0, 0.8])
        plotter.camera_position = [cam_pos.tolist(), centroid.tolist(),[0, 0, 1]]
        plotter.camera.zoom(1.2)

    if INTERACTIVE_MODE:
        print("\n=======================================================")
        print("▶▶▶ 第一步：交互调色 ◀◀◀")
        print("请调整好视角，按 'q' 键保存视角并开始高分辨率渲染...")
        print("=======================================================\n")
        
        plotter.add_axes(viewport=(0, 0, 0.2, 0.2))
        plotter.show(auto_close=False)
        
        # --- 核心逻辑：记录用户调整好的相机位置 ---
        saved_camera_pos = plotter.camera_position
        plotter.close() # 关闭当前这个“缩水”的窗口

        print("▶▶▶ 第二步：正在后台生成超清渲染图... ◀◀◀")
        
        # 创建一个全新的后台渲染器，强制 2500x1000
        final_plotter = pv.Plotter(off_screen=True, window_size=(4000, 2000))
        final_plotter.set_background("white")
        final_plotter.add_axes(
            viewport=(0.5, -0.25, 1.4, 0.55),  # 调整坐标轴占屏幕的比例 (xmin, ymin, xmax, ymax)
            line_width=20,               # 坐标轴线宽，让轴更粗更显眼
            label_size=(0.2, 0.1),     # 标签文字大小 (宽度, 高度)
        )
        # 这里为了简单，我们直接复用绘制逻辑。
        # 注意：这里需要再次调用 draw_uavs，或者在前面把 mesh 存起来。
        # 最简单的方法是重新执行一遍添加逻辑：
        draw_uavs_to_plotter(final_plotter, log_data['attackers'], tracked_atts, '#FF3333', base_uav_mesh, t_start, t_end, times, Z_SHRINK_RATIO)
        draw_uavs_to_plotter(final_plotter, log_data['defenders'], tracked_defs, '#3333FF', base_uav_mesh, t_start, t_end, times, Z_SHRINK_RATIO)
        
        final_plotter.enable_anti_aliasing('msaa')
        final_plotter.enable_ssao(radius=0.6)
        # 应用刚才保存的视角
        final_plotter.camera_position = saved_camera_pos        
        final_plotter.screenshot(output_img_path)
        final_plotter.close()
    else:
        # 静默模式直接离线渲染
        plotter.screenshot(output_img_path)
        plotter.close()

    # if INTERACTIVE_MODE:
    #     print("\n=======================================================")
    #     print("▶▶▶ 交互模式已开启 ◀◀◀")
    #     print("请用鼠标左键旋转、右键/滚轮缩放，找到最完美的追逐视角！")
    #     print("【重要】调整满意后，按键盘上的字母 'q' 键退出，程序将自动保存当前视角的截图！")
    #     print("=======================================================\n")
        
    #     # 显示坐标轴，帮助你辨认方向
    #     plotter.add_axes(
    #         viewport=(0.6, 0.1, 1.0, 0.5),  # 调整坐标轴占屏幕的比例 (xmin, ymin, xmax, ymax)
    #         line_width=5,               # 坐标轴线宽，让轴更粗更显眼
    #         label_size=(0.4, 0.16),     # 标签文字大小 (宽度, 高度)
    #     )
    #     plotter.show(auto_close=False)  # 阻塞等待用户按 q
        
    #     # 用户按 q 退出后，以用户最后停留的视角截图保存
    #     plotter.screenshot(output_img_path, window_size=(2800, 1000))
    #     plotter.close()
    # else:
    #     # 静默后台渲染保存
    #     plotter.screenshot(output_img_path)
    #     plotter.close()

    print(f"\n[Success] 3D render saved successfully to: {output_img_path}")

if __name__ == '__main__':
    render_chase_scene()