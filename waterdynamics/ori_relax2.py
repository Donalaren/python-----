import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.distances import distance_array
from tqdm import tqdm
import warnings

class WaterOrientationalRelaxation:
    """计算指定区域内水分子的二阶勒让德多项式取向弛豫函数
    
    特点：
    1. 支持MDAnalysis原子选择语言的各种几何选区
    2. 动态跟踪水分子进出区域
    3. 只考虑在区域内连续停留的时间段
    4. 不进行归一化，以保持原始统计特性
    """
    
    def __init__(self, u, selection_string=None, region_bounds=None, 
                 oh_selection='name OW', h1_selection='name HW1', h2_selection='name HW2'):
        """
        初始化分析对象
        
        参数:
        ----------
        u : MDAnalysis.Universe
            MDAnalysis Universe对象
        selection_string : str, optional
            MDAnalysis原子选择语言字符串。如果提供，将使用此选择动态确定区域。
            例如: "around 3.5 protein", "sphzone 6.0 (protein and resid 130)"
        region_bounds : list or tuple, optional
            立方体区域边界 [(x_min, x_max), (y_min, y_max), (z_min, z_max)]。
            如果同时提供selection_string和region_bounds，优先使用selection_string。
        oh_selection : str
            氧原子的选择语句
        h1_selection : str
            第一个氢原子的选择语句
        h2_selection : str
            第二个氢原子的选择语句
        """
        self.u = u
        
        # 保存选择语句
        self.selection_string = selection_string
        self.region_bounds = region_bounds
        self.oh_selection_str = oh_selection
        self.h1_selection_str = h1_selection
        self.h2_selection_str = h2_selection
        
        # 选择所有氧原子和氢原子（用于后续筛选）
        self.all_oxygens = u.select_atoms(oh_selection)
        self.all_hydrogens1 = u.select_atoms(h1_selection)
        self.all_hydrogens2 = u.select_atoms(h2_selection)
        
        # 检查原子数是否匹配
        if not (len(self.all_oxygens) == len(self.all_hydrogens1) == len(self.all_hydrogens2)):
            raise ValueError("氧原子和氢原子数不匹配！")
        
        # 获取氧原子的索引映射（用于快速查找）
        self.oxygen_indices = {atom.id: idx for idx, atom in enumerate(self.all_oxygens)}
        self.n_waters = len(self.all_oxygens)
        
        # 存储水分子的取向矢量
        self.orientations = None
        
        # 存储结果
        self.correlation_function = None
        self.counts = None
        self.lag_times = None
        
        # 存储分析参数
        self.analysis_params = {}
        
        print(f"初始化完成，共找到 {self.n_waters} 个水分子")
        if self.selection_string:
            print(f"将使用动态选区: {self.selection_string}")
        elif self.region_bounds:
            print(f"将使用立方体区域: {self.region_bounds}")
        else:
            print("警告: 未指定选区，将分析所有水分子")
    
    def compute_orientation_vectors(self, frame):
        """计算某一帧中所有水分子的取向矢量"""
        # 获取氧原子坐标
        oxy_coords = self.all_oxygens.positions
        
        # 计算两个O-H矢量
        oh1_vectors = self.all_hydrogens1.positions - oxy_coords
        oh2_vectors = self.all_hydrogens2.positions - oxy_coords
        
        # 计算取向矢量（水分子的偶极矩方向或对称轴方向）
        # 这里使用O-H矢量的平均值作为取向矢量
        orientation_vectors = (oh1_vectors + oh2_vectors) / 2.0
        
        # 归一化
        norms = np.linalg.norm(orientation_vectors, axis=1).reshape(-1, 1)
        norms[norms == 0] = 1.0  # 避免除以零
        orientation_vectors = orientation_vectors / norms
        
        return orientation_vectors
    
    def get_selection_in_frame(self, ts):
        """在当前帧中获取选区内的水分子索引"""
        
        # 如果使用立方体区域
        if self.region_bounds and not self.selection_string:
            positions = self.all_oxygens.positions
            x_in = (positions[:, 0] >= self.region_bounds[0][0]) & (positions[:, 0] <= self.region_bounds[0][1])
            y_in = (positions[:, 1] >= self.region_bounds[1][0]) & (positions[:, 1] <= self.region_bounds[1][1])
            z_in = (positions[:, 2] >= self.region_bounds[2][0]) & (positions[:, 2] <= self.region_bounds[2][1])
            in_region = x_in & y_in & z_in
            
            # 返回布尔数组
            return in_region
        
        # 如果使用动态选择语句
        elif self.selection_string:
            try:
                # 使用MDAnalysis选择语言选择当前帧在选区内的氧原子
                selected_oxygens = self.u.select_atoms(self.selection_string).intersection(self.all_oxygens)
                print(self.u.trajectory.frame)
                # 创建布尔数组，标记哪些水分子在选区内
                in_region = np.zeros(self.n_waters, dtype=bool)
                
                # 获取选中氧原子的索引
                for atom in selected_oxygens:
                    if atom.id in self.oxygen_indices:
                        idx = self.oxygen_indices[atom.id]
                        in_region[idx] = True
                
                return in_region
                
            except Exception as e:
                print(f"警告: 选择语句 '{self.selection_string}' 执行失败: {e}")
                # 返回全部为False的数组，避免程序崩溃
                return np.zeros(self.n_waters, dtype=bool)
        
        # 如果没有指定选区，则选择所有水分子
        else:
            return np.ones(self.n_waters, dtype=bool)
    
    def p2(self, cos_theta):
        """计算二阶勒让德多项式"""
        return 1.5 * cos_theta**2 - 0.5
    
    def compute_correlation(self, start_frame, end_frame, max_lag, progress=True):
        """
        计算取向弛豫函数
        
        参数:
        ----------
        start_frame : int
            起始帧索引
        end_frame : int
            结束帧索引
        max_lag : int
            最大时间延迟（帧数）
        progress : bool
            是否显示进度条
        
        返回:
        ----------
        correlation : ndarray
            弛豫函数值
        counts : ndarray
            每个时间延迟的统计计数
        lag_times : ndarray
            时间延迟数组
        """
        # 保存分析参数
        self.analysis_params['start_frame'] = start_frame
        self.analysis_params['end_frame'] = end_frame
        self.analysis_params['max_lag'] = max_lag
        self.analysis_params['dt'] = self.u.trajectory.dt if hasattr(self.u.trajectory, 'dt') else 1.0
        self.analysis_params['n_frames'] = end_frame - start_frame + 1
        
        # 初始化存储数组
        correlation = np.zeros(max_lag + 1, dtype=np.float64)
        counts = np.zeros(max_lag + 1, dtype=np.int64)
        
        # 存储所有帧的取向矢量和选区状态
        n_frames = end_frame - start_frame + 1
        self.orientations = np.zeros((n_frames, self.n_waters, 3), dtype=np.float64)
        in_region_flags = np.zeros((n_frames, self.n_waters), dtype=bool)
        
        # 遍历帧并计算取向矢量和选区状态
        print(f"读取轨迹并计算取向矢量...")
        
        # 统计选区内的水分子数量
        water_counts_per_frame = []
        
        for i, ts in enumerate(tqdm(self.u.trajectory[start_frame:end_frame+1], 
                                   total=n_frames, disable=not progress)):
            idx = i
            
            # 计算所有水分子的取向矢量
            self.orientations[idx] = self.compute_orientation_vectors(ts)
            
            # 动态获取当前帧选区内的水分子
            in_region_flags[idx] = self.get_selection_in_frame(ts)
            
            # 统计当前帧选区内的水分子数量
            water_counts_per_frame.append(np.sum(in_region_flags[idx]))
        
        # 计算平均每个帧选区内的水分子数量
        avg_water_count = np.mean(water_counts_per_frame)
        print(f"平均每个帧选区内的水分子数量: {avg_water_count:.1f}")
        
        # 计算每个水分子在区域内的连续停留时间段
        print(f"分析水分子在区域内的停留时间...")
        water_residence_segments = self._find_residence_segments(in_region_flags)
        
        # 计算相关函数
        print(f"计算取向相关函数...")
        
        # 为每个水分子和每个可能的起始帧计算相关函数
        for water_id in tqdm(range(self.n_waters), disable=not progress):
            # 获取该水分子的所有连续停留时间段
            segments = water_residence_segments[water_id]
            
            for segment in segments:
                start, end = segment
                segment_length = end - start
                
                # 计算该时间段内所有可能的起始点
                for t0 in range(start, end):
                    # 计算该起始点的最大可能延迟
                    max_possible_lag = min(max_lag, end - t0 - 1)
                    
                    # 计算相关函数
                    for lag in range(max_possible_lag + 1):
                        t = t0 + lag
                        
                        # 计算点积和P2
                        dot_product = np.dot(self.orientations[t0, water_id], 
                                           self.orientations[t, water_id])
                        # 确保点积在有效范围内
                        dot_product = np.clip(dot_product, -1.0, 1.0)
                        p2_value = self.p2(dot_product)
                        
                        correlation[lag] += p2_value
                        counts[lag] += 1
        
        # 计算平均值
        valid_mask = counts > 0
        if np.any(valid_mask):
            correlation[valid_mask] = correlation[valid_mask] / counts[valid_mask]
        
        # 存储结果
        self.correlation_function = correlation
        self.counts = counts
        self.lag_times = np.arange(max_lag + 1)
        
        return correlation, counts, np.arange(max_lag + 1)
    
    def _find_residence_segments(self, in_region_flags):
        """找出每个水分子在区域内的连续停留时间段"""
        n_frames, n_waters = in_region_flags.shape
        residence_segments = [[] for _ in range(n_waters)]
        
        for water_id in range(n_waters):
            in_segment = False
            segment_start = 0
            
            for frame in range(n_frames):
                if in_region_flags[frame, water_id] and not in_segment:
                    # 开始新的连续停留段
                    in_segment = True
                    segment_start = frame
                elif not in_region_flags[frame, water_id] and in_segment:
                    # 结束当前连续停留段
                    in_segment = False
                    residence_segments[water_id].append((segment_start, frame))
            
            # 如果最后一个帧仍在区域内
            if in_segment:
                residence_segments[water_id].append((segment_start, n_frames))
        
        return residence_segments
    
    def save_results_txt(self, filename_prefix):
        """保存结果到TXT文件"""
        if self.correlation_function is None:
            warnings.warn("尚未计算相关函数，无法保存结果")
            return
        
        # 保存弛豫函数数据
        data_filename = f"{filename_prefix}_correlation.txt"
        with open(data_filename, 'w') as f:
            # 写入头部信息
            f.write("# 水分子取向弛豫函数数据\n")
            f.write(f"# 分析时间: {np.datetime64('now')}\n")
            f.write("#" * 60 + "\n")
            f.write(f"# 分析参数:\n")
            f.write(f"#   起始帧: {self.analysis_params.get('start_frame', 'N/A')}\n")
            f.write(f"#   结束帧: {self.analysis_params.get('end_frame', 'N/A')}\n")
            f.write(f"#   最大时间延迟: {self.analysis_params.get('max_lag', 'N/A')} 帧\n")
            f.write(f"#   时间步长: {self.analysis_params.get('dt', 'N/A')} ps/帧\n")
            f.write(f"#   总帧数: {self.analysis_params.get('n_frames', 'N/A')}\n")
            
            if self.selection_string:
                f.write(f"#   动态选区: {self.selection_string}\n")
            elif self.region_bounds:
                f.write(f"#   立方体区域: {self.region_bounds}\n")
            else:
                f.write(f"#   选区: 全部水分子\n")
                
            f.write("#" * 60 + "\n")
            f.write(f"# 统计信息:\n")
            f.write(f"#   总水分子数: {self.n_waters}\n")
            f.write(f"#   C(0)值: {self.correlation_function[0]:.6f}\n")
            f.write(f"#   C(τ_max)值: {self.correlation_function[-1]:.6f}\n")
            
            # 计算相关时间（仅当函数衰减到足够小时）
            if np.min(self.correlation_function) < 0.1 and self.correlation_function[0] > 0:
                target_value = self.correlation_function[0] / np.e
                tau_idx = np.where(self.correlation_function < target_value)[0]
                if len(tau_idx) > 0:
                    tau_frames = self.lag_times[tau_idx[0]]
                    tau_time = tau_frames * self.analysis_params.get('dt', 1.0)
                    f.write(f"#   相关时间τ(1/e): {tau_frames} 帧 ({tau_time:.2f} ps)\n")
            
            f.write("#" * 60 + "\n")
            f.write("# 数据列说明:\n")
            f.write("# 列1: 时间延迟 (帧)\n")
            f.write("# 列2: 取向弛豫函数 C(t)\n")
            f.write("# 列3: 统计计数\n")
            f.write("# 列4: 时间延迟 (ps) [如果dt已知]\n")
            f.write("#" * 60 + "\n")
            
            # 写入数据列标题
            f.write(f"{'帧数':>10} {'C(t)':>15} {'计数':>10} {'时间(ps)':>15}\n")
            
            # 写入数据
            dt = self.analysis_params.get('dt', 1.0)
            for i, (lag, corr, count) in enumerate(zip(self.lag_times, self.correlation_function, self.counts)):
                time_ps = lag * dt
                f.write(f"{lag:10d} {corr:15.8f} {count:10d} {time_ps:15.6f}\n")
        
        print(f"弛豫函数数据已保存到: {data_filename}")
        
        # 保存详细的统计信息
        stats_filename = f"{filename_prefix}_detailed_stats.txt"
        with open(stats_filename, 'w') as f:
            f.write("水分子取向弛豫分析详细统计信息\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("1. 分析参数\n")
            f.write("-" * 40 + "\n")
            for key, value in self.analysis_params.items():
                f.write(f"   {key}: {value}\n")
            
            if self.selection_string:
                f.write(f"   动态选区: {self.selection_string}\n")
            elif self.region_bounds:
                f.write(f"   立方体区域: {self.region_bounds}\n")
            else:
                f.write(f"   选区: 全部水分子\n")
                
            f.write(f"   氧原子选择: {self.oh_selection_str}\n")
            f.write(f"   氢原子选择: {self.h1_selection_str}, {self.h2_selection_str}\n\n")
            
            f.write("2. 统计概要\n")
            f.write("-" * 40 + "\n")
            f.write(f"   总水分子数: {self.n_waters}\n")
            f.write(f"   总数据点: {np.sum(self.counts):,}\n")
            f.write(f"   有效时间延迟数: {np.sum(self.counts > 0)} / {len(self.counts)}\n\n")
            
            f.write("3. 弛豫函数关键值\n")
            f.write("-" * 40 + "\n")
            f.write(f"   C(0): {self.correlation_function[0]:.6f}\n")
            f.write(f"   C({self.lag_times[-1]}): {self.correlation_function[-1]:.6f}\n")
            f.write(f"   初始-最终差值: {self.correlation_function[0] - self.correlation_function[-1]:.6f}\n\n")
            
            f.write("4. 数据质量指标\n")
            f.write("-" * 40 + "\n")
            # 计算每个时间延迟的平均计数
            avg_counts = np.mean(self.counts[self.counts > 0]) if np.any(self.counts > 0) else 0
            max_counts = np.max(self.counts) if len(self.counts) > 0 else 0
            f.write(f"   平均统计计数: {avg_counts:.1f}\n")
            f.write(f"   最大统计计数: {max_counts}\n")
            
            # 找出计数不足的时间点
            low_count_points = np.sum(self.counts < 10)
            if low_count_points > 0:
                f.write(f"   警告: {low_count_points} 个时间点的统计计数小于10\n")
            
            f.write("\n5. 相关时间估计\n")
            f.write("-" * 40 + "\n")
            
            dt = self.analysis_params.get('dt', 1.0)
            thresholds = [0.5, 0.37, 0.1, 0.01]  # 1/2, 1/e, 0.1, 0.01
            
            for threshold in thresholds:
                target_value = self.correlation_function[0] * threshold
                tau_indices = np.where(self.correlation_function <= target_value)[0]
                
                if len(tau_indices) > 0:
                    tau_frame = tau_indices[0]
                    tau_time = tau_frame * dt
                    f.write(f"   衰减到 {threshold*100:.0f}% (C(t)={target_value:.4f}):\n")
                    f.write(f"     帧数: {tau_frame}\n")
                    f.write(f"     时间: {tau_time:.2f} ps\n")
                else:
                    f.write(f"   在分析时间范围内未衰减到 {threshold*100:.0f}%\n")
            
            f.write("\n6. 区域停留统计\n")
            f.write("-" * 40 + "\n")
            
            f.write(f"   分析帧范围: {self.analysis_params.get('start_frame', 'N/A')} - {self.analysis_params.get('end_frame', 'N/A')}\n")
            f.write(f"   总帧数: {self.analysis_params.get('n_frames', 'N/A')}\n")
        
        print(f"详细统计信息已保存到: {stats_filename}")


def main_analysis():
    """主分析函数示例"""
    print("=" * 70)
    print("水分子取向弛豫分析程序")
    print("支持MDAnalysis原子选择语言的动态选区")
    print("=" * 70)
    
    # 1. 请用户输入轨迹文件信息
    print("\n请输入轨迹文件信息:")
    top_file = input("拓扑文件路径 (默认prod.tpr): ").strip() or "prod.tpr"
    traj_file = input("轨迹文件路径 (默认prod.xtc): ").strip() or "prod.xtc"
    
    # 2. 选择选区模式
    print("\n请选择选区模式:")
    print("1. 立方体区域 (基于XYZ坐标范围)")
    print("2. 动态选区 (使用MDAnalysis原子选择语言)")
    print("3. 所有水分子")
    
    selection_mode = input("请输入选择 (1-3)(默认1): ").strip() or "1"
    
    selection_string = None
    region_bounds = None
    
    if selection_mode == '1':
        print("\n请定义立方体区域:")
        print("格式: x_min x_max y_min y_max z_min z_max (单位: Å)")
        print("示例: 0 20 0 20 0 20")
        
        bounds_input = input("请输入区域边界: ").strip() or "0 10000000 0 1000000 0 6.7"
        bounds_values = list(map(float, bounds_input.split()))
        
        if len(bounds_values) != 6:
            print("错误: 需要6个数值!")
            return
        
        region_bounds = [
            (bounds_values[0], bounds_values[1]),
            (bounds_values[2], bounds_values[3]),
            (bounds_values[4], bounds_values[5])
        ]
        
        print(f"分析区域: X[{bounds_values[0]}, {bounds_values[1]}], "
              f"Y[{bounds_values[2]}, {bounds_values[3]}], "
              f"Z[{bounds_values[4]}, {bounds_values[5]}]")
    
    elif selection_mode == '2':
        print("\n请输入MDAnalysis原子选择语言:")
        print("示例:")
        print("  - around 3.5 protein")
        print("  - sphzone 6.0 (protein and (resid 130 or resid 80))")
        print("  - cylayer 5 10 10 -8 protein")
        print("  - point 5.0 5.0 5.0 3.5")
        print("  - prop abs z <= 5.0")
        print("  - 等等...")
        
        selection_string = input("选择语句: ").strip()
        
        # 确保选择的是水分子（氧原子）
        # 我们可以将用户的选择语句与氧原子选择结合
        # 但这里先保留原始选择语句，在get_selection_in_frame中会处理
        print(f"动态选区: {selection_string}")
    
    elif selection_mode == '3':
        print("将分析所有水分子")
    else:
        print("错误的选择!")
        return
    
    # 3. 定义原子选择（根据力场）
    print("\n请选择水模型/力场:")
    print("1. SPC/E, TIP3P, TIP4P (原子名: OW, HW1, HW2)")
    print("2. CHARMM (原子名: O, H)")
    print("3. 其他 (自定义原子名)")
    
    water_model = input("请输入选择 (1-3)(默认1): ").strip() or "1"
    
    if water_model == '1':
        oh_sel = 'name OW'
        h1_sel = 'name HW1'
        h2_sel = 'name HW2'
    elif water_model == '2':
        oh_sel = 'name O'
        h1_sel = 'name H'
        h2_sel = 'name H'
    else:
        print("\n自定义原子选择:")
        oh_sel = input("氧原子选择语句 (如: name O): ").strip()
        h1_sel = input("第一个氢原子选择语句: ").strip()
        h2_sel = input("第二个氢原子选择语句: ").strip()
    
    # 4. 设置分析参数
    print("\n设置分析参数:")
    start_frame = int(input("起始帧 (默认: 0): ") or "0")
    end_frame = int(input("结束帧 (默认: -1 表示最后一帧): ") or "-1")
    max_lag = int(input("最大时间延迟 (帧数): ").strip())
    
    # 5. 加载轨迹
    print(f"\n加载轨迹: {top_file}, {traj_file}")
    try:
        u = mda.Universe(top_file, traj_file)
        
        if end_frame == -1:
            end_frame = len(u.trajectory) - 1
        
        print(f"轨迹信息:")
        print(f"  原子数: {len(u.atoms)}")
        print(f"  总帧数: {len(u.trajectory)}")
        print(f"  分析帧范围: {start_frame} - {end_frame} (共{end_frame-start_frame+1}帧)")
        
        # 检查时间步长
        if hasattr(u.trajectory, 'dt'):
            print(f"  时间步长: {u.trajectory.dt} ps/帧")
        else:
            print("  警告: 无法获取时间步长，将使用1.0 ps/帧")
        
    except Exception as e:
        print(f"加载轨迹时出错: {e}")
        return
    
    # 6. 创建分析对象
    print("\n创建分析对象...")
    analyzer = WaterOrientationalRelaxation(
        u=u,
        selection_string=selection_string,
        region_bounds=region_bounds,
        oh_selection=oh_sel,
        h1_selection=h1_sel,
        h2_selection=h2_sel
    )
    
    # 7. 计算弛豫函数
    print("\n开始计算取向弛豫函数...")
    try:
        correlation, counts, lag_times = analyzer.compute_correlation(
            start_frame=start_frame,
            end_frame=end_frame,
            max_lag=max_lag,
            progress=True
        )
        print("计算完成!")
    except Exception as e:
        print(f"计算过程中出错: {e}")
        return
    
    # 8. 保存结果
    print("\n保存结果...")
    output_prefix = input("输出文件前缀 (默认: water_orientation): ").strip() or "water_orientation"
    analyzer.save_results_txt(output_prefix)
    
    # 9. 简单绘图
    plot_choice = input("\n是否绘制弛豫函数图? (y/n)(默认n): ").strip().lower()
    if plot_choice == 'y':
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(10, 6))
            
            # 转换为时间 (ps)
            dt = analyzer.analysis_params.get('dt', 1.0)
            time_ps = lag_times * dt
            
            plt.plot(time_ps, correlation, 'b-', linewidth=2, label='C(t)')
            plt.xlabel('时间 (ps)', fontsize=12)
            plt.ylabel('二阶勒让德多项式取向相关函数', fontsize=12)
            plt.title('水分子取向弛豫函数', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            # 添加统计信息
            valid_points = np.sum(counts > 0)
            plt.text(0.02, 0.98, f"有效数据点: {valid_points}", 
                     transform=plt.gca().transAxes, fontsize=10,
                     verticalalignment='top', 
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.tight_layout()
            plot_filename = f"{output_prefix}_plot.png"
            plt.savefig(plot_filename, dpi=300)
            print(f"图形已保存到: {plot_filename}")
            
            plt.show()
            
        except ImportError:
            print("未找到matplotlib，无法绘图")
        except Exception as e:
            print(f"绘图时出错: {e}")
    
    print("\n分析完成!")
    print("=" * 70)


def example_selections():
    """展示各种选择语句的示例"""
    examples = [
        ("立方体区域", "region_bounds=[(0, 20), (0, 20), (0, 20)]", "使用固定XYZ范围"),
        ("蛋白质周围", "around 3.5 protein", "距离蛋白质3.5Å以内的水分子"),
        ("球形区域", "sphzone 6.0 (protein and resid 130)", "距离残基130的原子6Å球体内的水分子"),
        ("球形层", "sphlayer 2.4 6.0 (protein and (resid 130 or resid 80))", "距离残基130或80的原子2.4-6.0Å球壳内的水分子"),
        ("圆柱区域", "cyzone 15 4 -8 protein and resid 42", "沿Z轴方向，以残基42为中心，半径4Å，高15Å的圆柱内的水分子"),
        ("圆柱层", "cylayer 5 10 10 -8 protein", "沿Z轴方向，距离蛋白质原子5-15Å，高10Å的圆柱壳内的水分子"),
        ("点周围", "point 5.0 5.0 5.0 3.5", "距离点(5,5,5) 3.5Å以内的水分子"),
        ("平面约束", "prop abs z <= 5.0", "Z坐标绝对值小于等于5.0Å的水分子"),
        ("复合选择", "(around 3.5 protein) and (prop abs z <= 10)", "蛋白质周围3.5Å内且Z坐标绝对值小于10Å的水分子"),
    ]
    
    print("MDAnalysis选择语句示例:")
    print("=" * 80)
    for name, selection, desc in examples:
        print(f"{name:15} {selection:50} - {desc}")
    print("=" * 80)


if __name__ == "__main__":
    # 运行主分析函数
    main_analysis()
    
    # 如果想查看选择语句示例，可以取消下面的注释
    # example_selections()


def simple_usage_example():
    """简单使用示例（非交互式）"""
    # 加载轨迹
    u = mda.Universe("system.top", "traj.xtc")
    
    # 示例1: 使用动态选区（蛋白质周围3.5Å）
    analyzer1 = WaterOrientationalRelaxation(
        u=u,
        selection_string="around 3.5 protein",  # 动态选区
        oh_selection='name OW',
        h1_selection='name HW1',
        h2_selection='name HW2'
    )
    
    # 示例2: 使用球形区域（距离残基130的原子6Å以内）
    analyzer2 = WaterOrientationalRelaxation(
        u=u,
        selection_string="sphzone 6.0 (protein and resid 130)",
        oh_selection='name OW',
        h1_selection='name HW1',
        h2_selection='name HW2'
    )
    
    # 示例3: 使用圆柱区域
    analyzer3 = WaterOrientationalRelaxation(
        u=u,
        selection_string="cyzone 15 4 -8 protein and resid 42",
        oh_selection='name OW',
        h1_selection='name HW1',
        h2_selection='name HW2'
    )
    
    # 计算弛豫函数（以analyzer1为例）
    correlation, counts, lag_times = analyzer1.compute_correlation(
        start_frame=0,
        end_frame=1000,
        max_lag=200,
        progress=True
    )
    
    # 保存结果
    analyzer1.save_results_txt("protein_hydration")