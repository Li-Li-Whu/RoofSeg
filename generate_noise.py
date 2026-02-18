import numpy as np
import os
from scipy.spatial import cKDTree  # 引入KDTree用于快速距离计算
import glob

def add_large_noise_adaptive(input_txt, output_txt, n_samples=300, noise_scale_ratio=0.5, threshold_multiplier=5.0, sigma_ratio=0.01):
    """
    读取txt点云，添加大幅度噪声，并根据点云密度自动过滤过近的噪声点。

    Args:
        input_txt: 输入路径
        output_txt: 输出路径
        n_samples: 初始生成的噪声点数量
        noise_scale_ratio: 噪声生成的范围（相对于物体尺寸）
        threshold_multiplier: 阈值倍数。
                              剔除距离阈值 = 平均点间距 * threshold_multiplier
                              (例如设为 5.0，即距离小于 5倍平均间距 的噪声点会被剔除)
    """
    # 1. 读取数据
    # print(f"正在读取: {input_txt}")
    data = np.loadtxt(input_txt)
    points = data[:, :3]  # (N, 3)
    total_points = points.shape[0]

    # --- 2. 构建 KD-Tree ---
    # print("构建空间索引 (KD-Tree)...")
    tree = cKDTree(points)

    # --- 3. 计算平均点间距 (Average Point Spacing) ---
    # query(points, k=2) 会返回每个点最近的2个点：
    # 第1个是它自己 (距离为0)，第2个是真正的最近邻居
    # print("正在计算点云平均密度...")
    dists, _ = tree.query(points, k=2)

    # 取第2列 (索引为1)，即最近邻距离
    nearest_neighbor_dists = dists[:, 1]
    avg_spacing = np.mean(nearest_neighbor_dists)
    # print(f"点间平均距离：{avg_spacing}")

    # 设定过滤阈值
    min_dist_threshold = avg_spacing * threshold_multiplier

    # print(f"  > 平均点间距: {avg_spacing:.6f}")
    # print(f"  > 设定过滤阈值 (x{threshold_multiplier}): {min_dist_threshold:.6f}")

    # --- 4. 生成候选噪声点 ---
    # 计算物体尺寸用于生成大幅度噪声
    min_coords = np.min(points, axis=0)
    max_coords = np.max(points, axis=0)
    max_span = np.max(max_coords - min_coords)
    noise_scale = max_span * noise_scale_ratio
    sigma = max_span * sigma_ratio 
    # print(f"max_span: {max_span}")
    # print(f"sigma: {sigma}")
    # sigma = sigma_ratio

    noise = np.random.normal(0, sigma, points.shape)
    data[:, :3] += noise


    # 随机采样并添加扰动
    replace = True if total_points < n_samples else False
    chosen_indices = np.random.choice(total_points, n_samples, replace=replace)
    noise_points = data[chosen_indices].copy()

    # print(f"生成 {n_samples} 个候选噪声点 (扰动范围 +/- {noise_scale:.4f})...")
    offsets = np.random.uniform(-noise_scale, noise_scale, (n_samples, 3))
    noise_points[:, :3] += offsets

    # --- 5. 过滤过近的噪声点 ---
    # 查询噪声点到最近原始点的距离 (k=1)
    noise_dists, _ = tree.query(noise_points[:, :3], k=1)

    # 核心过滤逻辑：保留距离 > 阈值的点
    valid_mask = noise_dists > min_dist_threshold
    final_noise_points = noise_points[valid_mask]
    final_noise_points[:, 3] = -1
    final_noise_points[:, 4] = 1

    N = len(data) + len(final_noise_points)
    noise_label = np.ones((N, 1), dtype=np.float32)
    if len(final_noise_points) > 0:
        noise_label[len(data):, 0] = 0.0

    n_kept = len(final_noise_points)
    n_rejected = n_samples - n_kept

    # print(f"过滤结果: 保留 {n_kept} / {n_samples} (剔除 {n_rejected} 个距离小于 {min_dist_threshold:.6f} 的点)")

    # --- 6. 保存 ---
    if n_kept > 0:
        final_data = np.vstack((data, final_noise_points))
        final_data = np.hstack((final_data, noise_label))

    else:
        print("警告: 所有噪声点均被剔除，仅保存原始数据。")
        final_data = data
        final_data = np.hstack((final_data, noise_label))

    print(f"保存到: {output_txt}")
    np.random.shuffle(final_data)
    np.savetxt(output_txt, final_data, fmt='%.6f')



# --- 运行示例 ---
if __name__ == "__main__":
    # 假设你有一个之前生成的 part 文件
    base_path = "/data1/RoofSeg/building3d/scans/"
    output_path = "/data1/RoofSeg/building3d/scans_noise_0.015/"
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    files_all = sorted(glob.glob(os.path.join(base_path, "*.txt")))
    for file in files_all:
        input_file = file
        scan_name = os.path.basename(file)
        print(scan_name)
        output_file = output_path + scan_name
        # 如果没有文件，先生成一个假的

        # if not os.path.exists(input_file):
        #     # 生成 1000 个随机点作为测试数据
        #     dummy_data = np.random.rand(1000, 4)
        #     dummy_data[:, 3] = 0  # ID
        #     np.savetxt(input_file, dummy_data)

        # 执行加噪
        # noise_scale_ratio=0.5 意味着噪声会飞出物体半径的 50% 左右，属于较大幅度
        # add_large_noise_to_txt(input_file, output_file, n_samples=300, noise_scale_ratio=0.5)


        add_large_noise_adaptive(input_file, output_file,
                               n_samples=300,
                               noise_scale_ratio=0.5,
                               threshold_multiplier=20.0,
                               sigma_ratio=0.015)

