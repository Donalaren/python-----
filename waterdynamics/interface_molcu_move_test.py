import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis as HBA
from MDAnalysis.analysis.align import rotation_matrix  # [新增] 引入旋转矩阵计算
from multiprocessing import Pool
from tqdm import tqdm
import warnings

# 忽略一些不必要的警告
warnings.filterwarnings('ignore')

class WaterAnalyzer:
    def __init__(self, topology, trajectory, residue_range=(1057, 1152), ice_core_selection=None):
        """
        初始化分析器
        
        Parameters:
        -----------
        topology : str
            拓扑文件路径
        trajectory : str
            轨迹文件路径
        residue_range : tuple
            残基范围 (start, end)
        ice_core_selection : str, optional
            [新增] 用于对齐的冰核原子选择语句 (例如: "name OW and prop z > 10 and prop z < 30")
            如果不提供，将无法进行准确的位置修正（无法消除System Drift）。
        """
        # 加载轨迹
        print("加载轨迹...")
        self.u = mda.Universe(topology, trajectory)
        
        # 选择目标水分子 (Residue range)
        self.residue_range = residue_range
        self.water_selection = f"resid {residue_range[0]}:{residue_range[1]} and name OW"
        self.water_selection_H = f"resid {residue_range[0]}:{residue_range[1]} and name HW1 HW2"
        self.selected_waters = self.u.select_atoms(self.water_selection)
        self.selected_waters_H = self.u.select_atoms(self.water_selection_H)
        
        # [新增] 处理冰核选择 (Reference Group)
        self.ice_core_selection = ice_core_selection
        if self.ice_core_selection:
            self.ice_core_atoms = self.u.select_atoms(self.ice_core_selection)
            print(f"冰核(参考组)包含 {len(self.ice_core_atoms)} 个原子")
            if len(self.ice_core_atoms) == 0:
                raise ValueError("错误: 选定的冰核为空，请检查 ice_core_selection 语句是否正确匹配了原子。")
        else:
            print("警告: 未设置 ice_core_selection，将跳过动态对齐（结果包含整体漂移）。")
            self.ice_core_atoms = None
        
        # 获取所有水分子（用于氢键计算）
        self.all_waters = self.u.select_atoms("name OW")
        
        # 存储初始结构信息
        self.initial_frame_data = {}
        
        # [新增] 存储参考帧的冰核信息，用于后续对齐
        self.ref_core_com = None
        self.ref_core_coords_centered = None
        
        self.water_classes = {}  # 存储每个水分子的类别
        
        print(f"轨迹中共有 {len(self.all_waters)} 个水分子")
        print(f"选定 {len(self.selected_waters)} 个水分子 (残基 {residue_range[0]}-{residue_range[1]})")
        print(f"轨迹总帧数: {len(self.u.trajectory)}")
        
        # 氢键分析的原子组预定义
        self.donor_atoms = self.u.select_atoms("name HW1 HW2")
        self.acceptor_atoms = self.u.select_atoms("name OW")
    
    def calculate_hydrogen_bonds(self, frame_idx):
        """使用MDAnalysis的HydrogenBondAnalysis计算氢键"""
        # 设置当前帧
        self.u.trajectory[frame_idx]
        
        # 获取选定水分子的氧原子索引集合，用于快速查找
        selected_oxygen_indices = set(water.index for water in self.selected_waters)
        
        # 创建氢键分析对象
        # 注意: 氢键计算依赖相对距离，不受整体平移/旋转影响，无需对齐
        hbonds = HBA(
            universe=self.u,
            donors_sel="name OW",
            hydrogens_sel="name HW1 HW2",
            acceptors_sel="name OW",
            d_a_cutoff=3.5,  # 氧-氧距离 cutoff
            d_h_a_angle_cutoff=150,  # D-H-A角度 cutoff
            update_selections=False
        )
        
        # 运行氢键分析 (单帧)
        hbonds.run(start=frame_idx, stop=frame_idx+1, verbose=False)
        
        # 统计每个选定水分子的氢键数
        hbond_counts = {water.index: 0 for water in self.selected_waters}
        h_hbond_counts = {water_H.index: 0 for water_H in self.selected_waters_H}
        
        # 遍历氢键结果
        if len(hbonds.hbonds) > 0:
            # hbonds.hbonds格式: [frame, donor_index, hydrogen_index, acceptor_index, distance, angle]
            for hbond in hbonds.hbonds:
                donor_idx = int(hbond[1])
                h_idx = int(hbond[2])
                acceptor_idx = int(hbond[3])
                
                # 如果给体氧在选定水分子中
                if donor_idx in selected_oxygen_indices:
                    hbond_counts[donor_idx] += 1
                    h_hbond_counts[h_idx] += 1
                
                # 如果受体氧在选定水分子中
                if acceptor_idx in selected_oxygen_indices:
                    hbond_counts[acceptor_idx] += 1
        
        # 恢复指针 (虽然主要由外部控制，但好习惯)
        self.u.trajectory[frame_idx]
        return hbond_counts, h_hbond_counts
        
    def classify_waters(self, start_frame):
        """在第0帧对选定水分子进行分类，并确立对齐基准"""
        print("\n在第2帧对选定水分子进行分类...")
        
        # 先设置到第0帧 (Reference Frame)
        self.u.trajectory[start_frame+2]
        
        # [新增] 确立参考系：计算第0帧冰核的COM和去质心坐标
        if self.ice_core_atoms is not None:
            self.ref_core_com = self.ice_core_atoms.center_of_mass()
            # 存储去质心后的坐标，这是计算旋转矩阵必须的参照物
            # ref_core_coords_centered 形状为 (N, 3)
            self.ref_core_coords_centered = self.ice_core_atoms.positions - self.ref_core_com
            print(f"已建立参考坐标系 (Frame {start_frame+2})")

        # 计算氢键数
        hbond_counts, h_hbond_counts = self.calculate_hydrogen_bonds(start_frame)
        
        # 输出氢键数分布用于调试
        hbond_values = list(hbond_counts.values())
        print(f"氢键数分布: {dict(zip(*np.unique(hbond_values, return_counts=True)))}")
        print(f"平均氢键数: {np.mean(hbond_values):.2f}")
        
        # 创建字典来存储各类的水分子残基号
        class_residues = {1: [], 2: [], 3: [], 4: []}
        
        # 存储初始信息并分类
        for water in self.selected_waters:
            water_idx = water.index
            
            # [说明] 初始位置本身就是“参考位置”，所以直接存储即可，不需要对齐
            self.initial_frame_data[water_idx] = {
                'position': water.position.copy(),
                'dipole': None,
                'resid': water.resid,
                'initial_hbonds': hbond_counts[water_idx]
            }
            
            # 计算偶极矩矢量（从氧指向两个氢的中点）
            h1 = self.u.select_atoms(f"resid {water.resid} and name HW1")[0]
            h2 = self.u.select_atoms(f"resid {water.resid} and name HW2")[0]
            h_mid = (h1.position + h2.position) / 2
            dipole_vec = h_mid - water.position
            dipole_norm = dipole_vec / np.linalg.norm(dipole_vec)
            self.initial_frame_data[water_idx]['dipole'] = dipole_norm
            
            # 获取氢键数
            hbonds = hbond_counts[water_idx]
            oh1_hbonds = h_hbond_counts[water_idx+1]
            oh2_hbonds = h_hbond_counts[water_idx+2]
            
            # 分类逻辑
            if hbonds == 4.0:  # 第一类：4个氢键
                self.water_classes[water_idx] = 1
                class_residues[1].append(water.resid)
            elif hbonds == 3.0:  # 3个氢键                
                if oh1_hbonds == 1 and oh2_hbonds == 1:
                    # 第二类：DDA
                    self.water_classes[water_idx] = 2
                    class_residues[2].append(water.resid)
                else:
                    # 第三类：DAA
                    self.water_classes[water_idx] = 3
                    class_residues[3].append(water.resid)
            else:
                # 第四类：氢键数较少
                self.water_classes[water_idx] = 4
                class_residues[4].append(water.resid)
        
        # 统计各类水分子数量
        class_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for cls in self.water_classes.values():
            class_counts[cls] += 1
        
        print(f"\n分类结果：")
        print(f"  第一类（DDAA）: {class_counts[1]} 个")
        print(f"  第二类（DAA）: {class_counts[2]} 个")
        print(f"  第三类（DDA）: {class_counts[3]} 个")
        print(f"  第四类（DA）: {class_counts[4]} 个")
        
        # 打印各类水分子的残基号 (简略显示)
        print(f"\n各类水分子残基号 (前20个):")
        for cls in [1, 2, 3, 4]:
            if class_residues[cls]:
                sorted_residues = sorted(set(class_residues[cls]))
                print(f"  第{cls}类 (共{len(sorted_residues)}个): {sorted_residues[:20]} ...")
            else:
                print(f"  第{cls}类: 无水分子")
        
        return class_counts

    def analyze_frame(self, frame_idx):
        """分析单帧 (包含动态对齐逻辑)"""
        # 设置当前帧
        self.u.trajectory[frame_idx]
        
        # [新增] 计算对齐参数 (Rotation Matrix R and Translation)
        R = None
        curr_core_com = None
        
        if self.ice_core_atoms is not None:
            # 1. 计算当前帧冰核COM
            curr_core_com = self.ice_core_atoms.center_of_mass()
            # 2. 计算当前帧去质心坐标
            curr_core_coords_centered = self.ice_core_atoms.positions - curr_core_com
            
            # 3. 计算旋转矩阵 R
            # rotation_matrix 返回 R, rmsd
            # 这里的 R 是将 curr_core 旋转到与 ref_core 对齐的矩阵
            # 数学关系: (positions - center) * R -> ref_positions
            R, rmsd = rotation_matrix(curr_core_coords_centered, self.ref_core_coords_centered)
        
        # 初始化结果容器
        results = {
            'frame': frame_idx,
            'time': self.u.trajectory.time,
            'hbonds': {1: [], 2: [], 3: [], 4: []},
            'position_dev': {1: [], 2: [], 3: [], 4: []},
            'dipole_angle': {1: [], 2: [], 3: [], 4: []}
        }
        
        # 计算当前帧的氢键 (直接计算，不需对齐)
        hbond_counts = self.calculate_hydrogen_bonds(frame_idx)[0]
        
        # 分析每个选定水分子
        for water in self.selected_waters:
            water_idx = water.index
            water_class = self.water_classes.get(water_idx, 3)
            
            if water_class not in [1, 2, 3, 4]:
                continue
            
            # 1. 氢键数
            results['hbonds'][water_class].append(hbond_counts[water_idx])
            
            # 2. 位置偏离（与第0帧比较，需应用对齐）
            init_pos = self.initial_frame_data[water_idx]['position']
            curr_pos_raw = water.position # 原始坐标（包含漂移）
            
            if R is not None:
                # 步骤: 
                # 1. 减去当前帧质心 (平移到原点)
                # 2. 应用旋转 R (修正转动)
                # 3. 加上参考帧质心 (平移回参考系)
                pos_centered = curr_pos_raw - curr_core_com
                curr_pos_aligned = pos_centered.dot(R) + self.ref_core_com
            else:
                curr_pos_aligned = curr_pos_raw
            
            pos_dev = np.linalg.norm(curr_pos_aligned - init_pos)
            results['position_dev'][water_class].append(pos_dev)
            
            # 3. 偶极矩角度偏离（与第0帧比较，需应用对齐）
            h1 = self.u.select_atoms(f"resid {water.resid} and name HW1")[0]
            h2 = self.u.select_atoms(f"resid {water.resid} and name HW2")[0]
            h_mid = (h1.position + h2.position) / 2
            
            # 原始偶极矢量
            dipole_vec_raw = h_mid - water.position
            
            if np.linalg.norm(dipole_vec_raw) > 0:
                # 步骤: 矢量只需要旋转修正，不需要平移修正
                if R is not None:
                    dipole_vec_aligned = dipole_vec_raw.dot(R)
                else:
                    dipole_vec_aligned = dipole_vec_raw
                
                # 归一化
                dipole_norm = dipole_vec_aligned / np.linalg.norm(dipole_vec_aligned)
                init_dipole = self.initial_frame_data[water_idx]['dipole']
                
                # 计算角度偏离
                cos_angle = np.dot(dipole_norm, init_dipole)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.degrees(np.arccos(cos_angle))
                results['dipole_angle'][water_class].append(angle)
            else:
                results['dipole_angle'][water_class].append(0.0)
        
        return results
    
    def parallel_analysis(self, start_frame=0, stop_frame=None, step=1, n_workers=1):
        """
        并行分析轨迹
        
        Parameters:
        -----------
        start_frame : int
            起始帧索引
        stop_frame : int or None
            结束帧索引（不包括）
        step : int
            步长
        n_workers : int
            并行工作进程数
        """
        print("开始分析轨迹...")
        
        n_frames = len(self.u.trajectory)
        if stop_frame is None:
            stop_frame = n_frames
        elif stop_frame > n_frames:
            stop_frame = n_frames
        
        frame_indices = list(range(start_frame, stop_frame, step))
        print(f"分析范围: 第{start_frame}帧到第{stop_frame-1}帧，步长{step}")
        print(f"共分析 {len(frame_indices)} 帧")
        
        if len(frame_indices) < 10 or n_workers <= 1:
            print("使用串行分析...")
            results = []
            for frame_idx in tqdm(frame_indices, desc="分析进度"):
                results.append(self.analyze_frame(frame_idx))
        else:
            print(f"使用 {n_workers} 个进程并行分析...")
            # 使用 Pool 并行
            # 注意：在 Linux 上 Fork 模式可以共享 Universe 对象（只读）
            # analyze_frame 内部独立计算每帧的 Rotation，互不干扰
            pool = Pool(n_workers)
            results = list(tqdm(pool.imap(self.analyze_frame, frame_indices), 
                              total=len(frame_indices), desc="分析进度"))
            pool.close()
            pool.join()
        
        return results
    
    def calculate_statistics(self, results):
        """计算统计结果"""
        stats = {
            'time': [],
            'frame': [],
            'hbonds_mean': {1: [], 2: [], 3: [], 4: []},
            'pos_dev_mean': {1: [], 2: [], 3: [], 4: []},
            'pos_dev_std': {1: [], 2: [], 3: [], 4: []},
            'dipole_mean': {1: [], 2: [], 3: [], 4: []},
            'dipole_std': {1: [], 2: [], 3: [], 4: []}
        }
        
        for frame_result in results:
            stats['time'].append(frame_result['time'])
            stats['frame'].append(frame_result['frame'])
            
            for cls in [1, 2, 3, 4]:
                # 氢键平均数
                if frame_result['hbonds'][cls]:
                    stats['hbonds_mean'][cls].append(np.mean(frame_result['hbonds'][cls]))
                else:
                    stats['hbonds_mean'][cls].append(0)
                
                # 位置偏离统计
                if frame_result['position_dev'][cls]:
                    stats['pos_dev_mean'][cls].append(np.mean(frame_result['position_dev'][cls]))
                    stats['pos_dev_std'][cls].append(np.std(frame_result['position_dev'][cls]))
                else:
                    stats['pos_dev_mean'][cls].append(0)
                    stats['pos_dev_std'][cls].append(0)
                
                # 偶极矩角度统计
                if frame_result['dipole_angle'][cls]:
                    stats['dipole_mean'][cls].append(np.mean(frame_result['dipole_angle'][cls]))
                    stats['dipole_std'][cls].append(np.std(frame_result['dipole_angle'][cls]))
                else:
                    stats['dipole_mean'][cls].append(0)
                    stats['dipole_std'][cls].append(0)
        
        return stats
    
    def save_results(self, stats, output_prefix="water_analysis"):
        """保存结果到文件"""
        n_frames = len(stats['time'])
        
        # 1. 氢键数结果
        with open(f"{output_prefix}_hbonds.dat", 'w') as f:
            f.write("# 时间(ps) 帧数 第一类平均氢键数 第二类平均氢键数 第三类平均氢键数 第四类平均氢键数\n")
            for i in range(n_frames):
                f.write(f"{stats['time'][i]:.3f} {stats['frame'][i]} "
                       f"{stats['hbonds_mean'][1][i]:.3f} "
                       f"{stats['hbonds_mean'][2][i]:.3f} "
                       f"{stats['hbonds_mean'][3][i]:.3f} "
                       f"{stats['hbonds_mean'][4][i]:.3f}\n")
        
        # 2. 位置偏离结果
        with open(f"{output_prefix}_position.dat", 'w') as f:
            f.write("# 时间(ps) 帧数 第一类位置偏离(平均值) 第一类位置偏离(偏差) "
                   f"第二类位置偏离(平均值) 第二类位置偏离(偏差) "
                   f"第三类位置偏离(平均值) 第三类位置偏离(偏差) "
                   f"第四类位置偏离(平均值) 第四类位置偏离(偏差)\n")
            for i in range(n_frames):
                f.write(f"{stats['time'][i]:.3f} {stats['frame'][i]} "
                       f"{stats['pos_dev_mean'][1][i]:.6f} {stats['pos_dev_std'][1][i]:.6f} "
                       f"{stats['pos_dev_mean'][2][i]:.6f} {stats['pos_dev_std'][2][i]:.6f} "
                       f"{stats['pos_dev_mean'][3][i]:.6f} {stats['pos_dev_std'][3][i]:.6f} "
                       f"{stats['pos_dev_mean'][4][i]:.6f} {stats['pos_dev_std'][4][i]:.6f}\n")
        
        # 3. 偶极矩角度偏离结果
        with open(f"{output_prefix}_dipole.dat", 'w') as f:
            f.write("# 时间(ps) 帧数 第一类角度偏离(平均值) 第一类角度偏离(偏差) "
                   f"第二类角度偏离(平均值) 第二类角度偏离(偏差) "
                   f"第三类角度偏离(平均值) 第三类角度偏离(偏差) "
                   f"第四类角度偏离(平均值) 第四类角度偏离(偏差)\n")
            for i in range(n_frames):
                f.write(f"{stats['time'][i]:.3f} {stats['frame'][i]} "
                       f"{stats['dipole_mean'][1][i]:.6f} {stats['dipole_std'][1][i]:.6f} "
                       f"{stats['dipole_mean'][2][i]:.6f} {stats['dipole_std'][2][i]:.6f} "
                       f"{stats['dipole_mean'][3][i]:.6f} {stats['dipole_std'][3][i]:.6f} "
                       f"{stats['dipole_mean'][4][i]:.6f} {stats['dipole_std'][4][i]:.6f}\n")
        
        print(f"\n结果已保存到：")
        print(f"  {output_prefix}_hbonds.dat")
        print(f"  {output_prefix}_position.dat")
        print(f"  {output_prefix}_dipole.dat")
        
        # 打印一些统计摘要
        print(f"\n统计摘要:")
        print(f"总分析帧数: {n_frames}")
        print(f"时间范围: {stats['time'][0]:.2f} - {stats['time'][-1]:.2f} ps")
        
        for cls in [1, 2, 3, 4]:
            if len(stats['hbonds_mean'][cls]) > 0:
                avg_hbonds = np.mean(stats['hbonds_mean'][cls])
                avg_pos = np.mean(stats['pos_dev_mean'][cls]) if stats['pos_dev_mean'][cls] else 0
                avg_dipole = np.mean(stats['dipole_mean'][cls]) if stats['dipole_mean'][cls] else 0
                
                print(f"\n第{cls}类水分子:")
                print(f"  平均氢键数: {avg_hbonds:.2f}")
                print(f"  平均位置偏离: {avg_pos:.6f} Å")
                print(f"  平均偶极角偏离: {avg_dipole:.6f} 度")

def main():
    # ================= 配置参数 =================
    topology_file = "prod.tpr"   # 替换为你的拓扑文件
    trajectory_file = "prod.xtc" # 替换为你的轨迹文件
    residue_range = (1057, 1152)        # 需要分析的表面水分子残基范围
    
    # [关键设置] 冰核选择 (Ice Core Selection)
    # 请根据你的体系修改 Z 轴范围！
    # 这里的 Z 轴范围应该涵盖冰层最中心、最稳定的部分，避开两个界面。
    # 示例: "name OW and prop z > 15 and prop z < 25"
    ice_core_selection = "name OW and index 0:1055"
    
    start_frame = 0
    stop_frame = 1000 # 设置为 None 则跑完所有帧
    step = 1            # 轨迹步长
    n_workers = 72      # 并行核心数
    # ===========================================
    
    # 创建分析器
    analyzer = WaterAnalyzer(
        topology_file, 
        trajectory_file, 
        residue_range,
        ice_core_selection=ice_core_selection # 传入对齐基准
    )
    
    # 在第0帧分类水分子 (同时建立对齐参考系)
    analyzer.classify_waters(start_frame)
    
    # 分析轨迹
    print("\n开始并行分析轨迹...")
    results = analyzer.parallel_analysis(
        start_frame, 
        stop_frame, 
        step, 
        n_workers=n_workers
    )
    
    # 计算统计结果
    stats = analyzer.calculate_statistics(results)
    
    # 保存结果
    analyzer.save_results(stats, output_prefix="water_analysis")
    
    print("\n所有分析完成！")

if __name__ == "__main__":
    main()