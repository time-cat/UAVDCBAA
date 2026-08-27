import open3d as o3d
import os

def simplify_stl(input_path, output_path, target_faces=300):
    """
    使用 Open3D 对 STL 模型进行减面
    :param input_path: 输入的高精度 STL 路径
    :param output_path: 输出的低精度 STL 路径
    :param target_faces: 期望的目标面数 (Matplotlib建议 100~500 之间)
    """
    if not os.path.exists(input_path):
        print(f"找不到文件: {input_path}")
        return

    # 1. 读取原始网格模型
    print(f"正在读取模型: {input_path} ...")
    mesh = o3d.io.read_triangle_mesh(input_path)
    mesh.compute_vertex_normals()
    
    original_faces = len(mesh.triangles)
    print(f"原始模型面数: {original_faces}")

    if original_faces <= target_faces:
        print("原始面数已经很小，无需减面！")
        o3d.io.write_triangle_mesh(output_path, mesh)
        return

    # 2. 核心算法：使用 Quadric Error Metric (二次误差度量) 进行减面
    print(f"正在将模型减面至约 {target_faces} 个面...")
    mesh_smp = mesh.simplify_quadric_decimation(target_number_of_triangles=target_faces)
    
    # 重新计算法线以便渲染正常
    mesh_smp.compute_vertex_normals()
    
    final_faces = len(mesh_smp.triangles)
    print(f"减面完成！当前模型面数: {final_faces}")

    # 3. 导出简化后的模型
    o3d.io.write_triangle_mesh(output_path, mesh_smp)
    print(f"简化后的模型已保存至: {output_path}")

if __name__ == "__main__":
    # 执行减面操作 (建议将面数控制在 200 ~ 500 之间)
    simplify_stl("plot/plane.stl", "plot/plane_simplified.stl", target_faces=500)